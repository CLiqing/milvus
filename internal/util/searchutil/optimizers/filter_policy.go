// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package optimizers

import (
	"context"
	"encoding/json"
	"strings"

	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/extension"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/querypb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
)

const (
	searchHintsKey                   = "hints"
	searchRadiusKey                  = "radius"
	inFilterHint                     = "in_filter"
	iterativeFilterHint              = "iterative_filter"
	disableFilterHint                = "disable"
	defaultBuiltinInFilterSampleRows = int32(24)
	defaultBuiltinInFilterMaxRatio   = 0.70
)

func isKnownFilterHint(h string) bool {
	return h == "" || h == disableFilterHint || h == iterativeFilterHint || h == inFilterHint
}

// ResolveSearchFilterStrategy evaluates in-filter eligibility before Two-Stage
// Search runs. When autoFilterStrategy.enable is true, the installed
// InFilterQueryHook owns the decision regardless of any explicit request hint;
// when false (the default), only an explicit "in_filter" hint enables in-filter.
func ResolveSearchFilterStrategy(
	_ context.Context,
	req *querypb.SearchRequest,
	queryHook QueryHook,
	indexType string,
	scalarIndexTypes func(int64) []string,
) (bool, error) {
	if req == nil || req.GetReq() == nil {
		return false, nil
	}
	if req.GetReq().GetIsAdvanced() {
		return false, SanitizeSearchRequestInternalParams(req.GetReq())
	}
	if len(req.GetReq().GetSerializedExprPlan()) == 0 {
		return false, nil
	}
	var plan planpb.PlanNode
	if proto.Unmarshal(req.GetReq().GetSerializedExprPlan(), &plan) != nil {
		return false, nil
	}
	anns := plan.GetVectorAnns()
	queryInfo := anns.GetQueryInfo()
	if queryInfo == nil {
		return false, nil
	}
	params, hadInternal, err := decodeSanitizedSearchParams(queryInfo.GetSearchParams())
	if err != nil {
		return false, err
	}

	explicitHint := extractExplicitHint(queryInfo, params)
	if !isKnownFilterHint(explicitHint) {
		if hadInternal {
			return false, marshalUpdatedSearchParams(req, &plan, queryInfo, params)
		}
		return false, nil
	}

	policyHook, _ := queryHook.(extension.InFilterQueryHook)
	if policyHook == nil {
		policyHook = ActiveInFilterHook()
	}
	autoFilterEnabled := paramtable.Get().AutoIndexConfig.AutoFilterStrategyEnable.GetAsBool()
	_, isRange := params[searchRadiusKey]
	effectiveIndexType := indexType
	if effectiveIndexType == "" || effectiveIndexType == common.AutoIndexName {
		if paramtable.Get().AutoIndexConfig.Enable.GetAsBool() {
			if configured := paramtable.Get().AutoIndexConfig.IndexType.GetValue(); configured != "" {
				effectiveIndexType = configured
			}
		}
	}

	if autoFilterEnabled {
		hadExplicitHint := clearExplicitHint(queryInfo, params)
		var useInFilter bool
		var sampleRows int32
		if policyHook != nil && anns.GetPredicates() != nil {
			useInFilter, sampleRows = policyHook.ShouldUseInFilter(extension.FilterStrategyInput{
				AutoFilterEnabled: true,
				IndexType:         effectiveIndexType,
				ExplicitHint:      explicitHint,
				IsRangeSearch:     isRange,
				ScalarIndexTypes:  scalarIndexTypes,
				Anns:              anns,
			})
		}
		if useInFilter {
			if err := applyAutoInFilterParams(params, true, sampleRows); err != nil {
				return false, err
			}
			return true, marshalUpdatedSearchParams(req, &plan, queryInfo, params)
		}
		if hadInternal || hadExplicitHint {
			return false, marshalUpdatedSearchParams(req, &plan, queryInfo, params)
		}
		return false, nil
	}

	// autoFilterStrategy.enable == false (default):
	// 1) When an external InFilterQueryHook is installed (e.g. Cloud Kite), defer strictly
	//    to the hook (keeping gray-rollout default on Pre unless explicit in_filter is set).
	// 2) When no external hook is installed (pure open-source Milvus), enable built-in
	//    Fusing In-Filter on default empty hint for heavy non-prefix VarChar/String LIKE
	//    predicates (including composite expressions), while respecting explicit hints.
	if policyHook == nil && explicitHint == "" && !isRange && anns.GetPredicates() != nil &&
		paramtable.Get().QueryNodeCfg.BuiltinInFilterEnable.GetAsBool() &&
		shouldUseBuiltinOssInFilter(effectiveIndexType, scalarIndexTypes, anns) {
		if err := applyAutoInFilterParams(params, true, defaultBuiltinInFilterSampleRows); err != nil {
			return false, err
		}
		return true, marshalUpdatedSearchParams(req, &plan, queryInfo, params)
	}

	useInFilter := explicitHint == inFilterHint && !isRange && anns.GetPredicates() != nil
	if policyHook != nil && anns.GetPredicates() != nil {
		useInFilter, _ = policyHook.ShouldUseInFilter(extension.FilterStrategyInput{
			AutoFilterEnabled: false,
			IndexType:         effectiveIndexType,
			ExplicitHint:      explicitHint,
			IsRangeSearch:     isRange,
			ScalarIndexTypes:  scalarIndexTypes,
			Anns:              anns,
		})
	}
	if useInFilter {
		needUpdate := hadInternal
		if queryInfo.GetHints() != inFilterHint {
			queryInfo.Hints = inFilterHint
			needUpdate = true
		}
		if needUpdate {
			return true, marshalUpdatedSearchParams(req, &plan, queryInfo, params)
		}
		return true, nil
	}
	if hadInternal {
		return false, marshalUpdatedSearchParams(req, &plan, queryInfo, params)
	}
	return false, nil
}

// EvaluateBuiltinSegmentInFilter applies the built-in open-source segment-level
// filter-ratio guard when no external InFilterQueryHook is registered.
func EvaluateBuiltinSegmentInFilter(filterRatio float64) bool {
	cfg := &paramtable.Get().QueryNodeCfg
	if !cfg.BuiltinInFilterEnable.GetAsBool() {
		return false
	}
	maxRatio := cfg.BuiltinInFilterMaxRatio.GetAsFloat()
	if maxRatio < 0 || maxRatio > 1 {
		maxRatio = defaultBuiltinInFilterMaxRatio
	}
	return filterRatio >= 0.0 && filterRatio <= maxRatio+1e-9
}

func shouldUseBuiltinOssInFilter(indexType string, scalarIndexTypes func(int64) []string, anns *planpb.VectorANNS) bool {
	if anns == nil || anns.GetPredicates() == nil {
		return false
	}
	switch anns.GetVectorType() {
	case planpb.VectorType_FloatVector,
		planpb.VectorType_Float16Vector,
		planpb.VectorType_BFloat16Vector,
		planpb.VectorType_Int8Vector:
	default:
		return false
	}
	if qi := anns.GetQueryInfo(); qi != nil {
		if qi.GetGroupByFieldId() > 0 || len(qi.GetGroupByFieldIds()) > 0 ||
			qi.GetSearchIteratorV2Info() != nil || qi.GetMaterializedViewInvolved() {
			return false
		}
	}
	if !isBuiltinHnswIndexType(indexType) {
		return false
	}
	return hasBuiltinHeavyLikeExpr(anns.GetPredicates(), scalarIndexTypes)
}

func isBuiltinHnswIndexType(indexType string) bool {
	switch strings.ToUpper(strings.TrimSpace(indexType)) {
	case "", common.AutoIndexName, "HNSW", "HNSW_SQ", "HNSW_PQ", "HNSW_PRQ", "HNSW_RABITQ":
		return true
	default:
		return false
	}
}

func hasBuiltinHeavyLikeExpr(expr *planpb.Expr, scalarIndexTypes func(int64) []string) bool {
	if expr == nil {
		return false
	}
	switch node := expr.GetExpr().(type) {
	case *planpb.Expr_BinaryExpr:
		be := node.BinaryExpr
		if be == nil {
			return false
		}
		if be.GetOp() != planpb.BinaryExpr_LogicalAnd && be.GetOp() != planpb.BinaryExpr_LogicalOr {
			return false
		}
		return hasBuiltinHeavyLikeExpr(be.GetLeft(), scalarIndexTypes) ||
			hasBuiltinHeavyLikeExpr(be.GetRight(), scalarIndexTypes)
	case *planpb.Expr_UnaryExpr:
		ue := node.UnaryExpr
		if ue == nil || ue.GetOp() != planpb.UnaryExpr_Not {
			return false
		}
		return hasBuiltinHeavyLikeExpr(ue.GetChild(), scalarIndexTypes)
	case *planpb.Expr_UnaryRangeExpr:
		ure := node.UnaryRangeExpr
		col := ure.GetColumnInfo()
		if ure == nil || col == nil || col.GetIsElementLevel() {
			return false
		}
		if col.GetDataType() != schemapb.DataType_VarChar && col.GetDataType() != schemapb.DataType_String {
			return false
		}
		switch ure.GetOp() {
		case planpb.OpType_InnerMatch, planpb.OpType_PostfixMatch:
		case planpb.OpType_Match:
			if hasFixedLikePrefix(ure.GetValue().GetStringVal()) {
				return false
			}
		default:
			return false
		}
		if scalarIndexTypes != nil {
			for _, idx := range scalarIndexTypes(col.GetFieldId()) {
				up := strings.ToUpper(strings.TrimSpace(idx))
				if up == "NGRAM" || up == "FMINDEX" {
					return false
				}
			}
		}
		return true
	default:
		return false
	}
}

func hasFixedLikePrefix(pattern string) bool {
	if pattern == "" {
		return false
	}
	if pattern[0] == '\\' {
		return len(pattern) > 1
	}
	return pattern[0] != '%' && pattern[0] != '_'
}

func clearExplicitHint(queryInfo *planpb.QueryInfo, params map[string]json.RawMessage) bool {
	var cleared bool
	if queryInfo.GetHints() != "" && !queryInfo.GetMaterializedViewInvolved() {
		queryInfo.Hints = ""
		cleared = true
	}
	if _, ok := params[searchHintsKey]; ok {
		delete(params, searchHintsKey)
		cleared = true
	}
	return cleared
}

func decodeSanitizedSearchParams(raw string) (map[string]json.RawMessage, bool, error) {
	if raw == "" {
		return make(map[string]json.RawMessage), false, nil
	}
	var params map[string]json.RawMessage
	if err := json.Unmarshal([]byte(raw), &params); err != nil {
		return nil, false, merr.WrapErrParameterInvalidMsg("invalid search params: %s", err)
	}
	if params == nil {
		params = make(map[string]json.RawMessage)
	}
	_, hadAuto := params[common.AutoInFilterKey]
	_, hadSample := params[common.AutoInFilterSampleRowsKey]
	delete(params, common.AutoInFilterKey)
	delete(params, common.AutoInFilterSampleRowsKey)
	return params, hadAuto || hadSample, nil
}

// inspectInFilterSearchParams parses auto in-filter flags and explicit
// in_filter hints in a single JSON unmarshal pass before queryHook.Run.
func inspectInFilterSearchParams(queryInfo *planpb.QueryInfo, isSecondStageSearch bool) (autoInFilter bool, sampleRows int32, explicitInFilter bool) {
	if queryInfo == nil {
		return false, 0, false
	}
	explicitInFilter = queryInfo.GetHints() == inFilterHint
	raw := queryInfo.GetSearchParams()
	if raw == "" {
		return false, 0, explicitInFilter
	}
	var params map[string]json.RawMessage
	if json.Unmarshal([]byte(raw), &params) != nil {
		return false, 0, explicitInFilter
	}
	if !explicitInFilter && extractExplicitHint(queryInfo, params) == inFilterHint {
		explicitInFilter = true
	}
	if !isSecondStageSearch {
		var enabled bool
		if rawAuto, ok := params[common.AutoInFilterKey]; ok && json.Unmarshal(rawAuto, &enabled) == nil && enabled {
			autoInFilter = true
			if rawRows, ok := params[common.AutoInFilterSampleRowsKey]; ok {
				_ = json.Unmarshal(rawRows, &sampleRows)
			}
		}
	}
	return autoInFilter, sampleRows, explicitInFilter
}

func setAutoInFilterFlag(raw string, enabled bool, sampleRows int32) (string, error) {
	params, _, err := decodeSanitizedSearchParams(raw)
	if err != nil {
		return "", err
	}
	if err := applyAutoInFilterParams(params, enabled, sampleRows); err != nil {
		return "", err
	}
	encoded, err := json.Marshal(params)
	if err != nil {
		return "", err
	}
	return string(encoded), nil
}

func applyAutoInFilterParams(params map[string]json.RawMessage, enabled bool, sampleRows int32) error {
	if !enabled {
		return nil
	}
	params[common.AutoInFilterKey] = json.RawMessage("true")
	if sampleRows > 0 {
		encodedRows, err := json.Marshal(sampleRows)
		if err != nil {
			return err
		}
		params[common.AutoInFilterSampleRowsKey] = encodedRows
	}
	return nil
}

func marshalUpdatedSearchParams(
	req *querypb.SearchRequest,
	plan *planpb.PlanNode,
	queryInfo *planpb.QueryInfo,
	params map[string]json.RawMessage,
) error {
	encoded, err := json.Marshal(params)
	if err != nil {
		return err
	}
	queryInfo.SearchParams = string(encoded)
	serialized, err := proto.Marshal(plan)
	if err != nil {
		return merr.WrapErrParameterInvalid("marshalable search plan", "plan with marshal error", err.Error())
	}
	req.Req.SerializedExprPlan = serialized
	return nil
}

func extractExplicitHint(queryInfo *planpb.QueryInfo, params map[string]json.RawMessage) string {
	if h := queryInfo.GetHints(); h != "" {
		return h
	}
	if raw, ok := params[searchHintsKey]; ok {
		var h string
		if json.Unmarshal(raw, &h) == nil {
			return h
		}
	}
	return ""
}

// SanitizeSearchRequestInternalParams strips reserved internal __auto_in_filter*
// keys from a search request (including every SubSearchRequest of a HybridSearch).
func SanitizeSearchRequestInternalParams(req *internalpb.SearchRequest) error {
	if req == nil {
		return nil
	}
	if req.GetIsAdvanced() {
		for _, sub := range req.GetSubReqs() {
			if sub == nil || len(sub.GetSerializedExprPlan()) == 0 {
				continue
			}
			sanitized, changed, err := sanitizeSerializedPlanBytes(sub.GetSerializedExprPlan())
			if err != nil {
				return err
			}
			if changed {
				sub.SerializedExprPlan = sanitized
			}
		}
		return nil
	}
	if len(req.GetSerializedExprPlan()) == 0 {
		return nil
	}
	sanitized, changed, err := sanitizeSerializedPlanBytes(req.GetSerializedExprPlan())
	if err != nil {
		return err
	}
	if changed {
		req.SerializedExprPlan = sanitized
	}
	return nil
}

func sanitizeSerializedPlanBytes(serialized []byte) ([]byte, bool, error) {
	var plan planpb.PlanNode
	if proto.Unmarshal(serialized, &plan) != nil {
		return serialized, false, nil
	}
	queryInfo := plan.GetVectorAnns().GetQueryInfo()
	if queryInfo == nil {
		return serialized, false, nil
	}
	params, hadInternal, err := decodeSanitizedSearchParams(queryInfo.GetSearchParams())
	if err != nil {
		return nil, false, err
	}
	if !hadInternal {
		return serialized, false, nil
	}
	encoded, err := json.Marshal(params)
	if err != nil {
		return nil, false, err
	}
	queryInfo.SearchParams = string(encoded)
	updated, err := proto.Marshal(&plan)
	if err != nil {
		return nil, false, merr.WrapErrParameterInvalid("marshalable search plan", "plan with marshal error", err.Error())
	}
	return updated, true, nil
}
