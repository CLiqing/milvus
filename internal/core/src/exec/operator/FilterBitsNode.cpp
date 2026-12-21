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

#include "FilterBitsNode.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <ratio>
#include <utility>
#include <vector>

#include "common/EasyAssert.h"
#include "common/Tracer.h"
#include "common/Types.h"
#include "exec/QueryContext.h"
#include "exec/expression/EvalCtx.h"
#include "exec/expression/ExprCache.h"
#include "exec/expression/OffsetPredicate.h"
#include "expr/ITypeExpr.h"
#include "fmt/core.h"
#include "log/Log.h"
#include "monitor/Monitor.h"
#include "plan/PlanNode.h"
#include "prometheus/histogram.h"
#include "segcore/segcore_init_c.h"

namespace milvus {
namespace exec {

namespace {

#if defined(__aarch64__) || defined(_M_ARM64)
constexpr const char* kInFilterProbeArch = "aarch64";
#elif defined(__x86_64__) || defined(_M_X64)
constexpr const char* kInFilterProbeArch = "x86_64";
#else
constexpr const char* kInFilterProbeArch = "other";
#endif

std::atomic<uint64_t> g_in_filter_probe_seq{0};

bool
EvaluateFilterRatioGate(const InFilterProbeConfig& cfg,
                        double sampled_ratio,
                        int64_t segment_rows,
                        int64_t topk,
                        bool is_disk_index) {
    if (std::isnan(sampled_ratio) || std::isinf(sampled_ratio) ||
        sampled_ratio < 0.0 || sampled_ratio >= 1.0) {
        return false;
    }
    if (cfg.max_filter_ratio_override >= 0.0 ||
        cfg.disk_max_filter_ratio_override >= 0.0 ||
        cfg.topk_ratio_threshold_override > 0.0) {
        if (segment_rows > 0 && segment_rows < 20000) {
            return false;
        }
        const double base_max = is_disk_index
                                    ? (cfg.disk_max_filter_ratio_override >= 0.0
                                           ? cfg.disk_max_filter_ratio_override
                                           : 0.80)
                                    : (cfg.max_filter_ratio_override >= 0.0
                                           ? cfg.max_filter_ratio_override
                                           : 0.90);
        const double topk_thresh = cfg.topk_ratio_threshold_override > 0.0
                                       ? cfg.topk_ratio_threshold_override
                                       : 0.0002;
        const double pass_rate = 1.0 - sampled_ratio;
        if (pass_rate <= 0.0) {
            return false;
        }
        double min_pass = 1.0 - base_max;
        if (topk > 0 && segment_rows > 0 && topk_thresh > 0.0) {
            const double topk_ratio =
                static_cast<double>(topk) / static_cast<double>(segment_rows);
            if (topk_ratio > topk_thresh) {
                min_pass *= (topk_ratio / topk_thresh);
            }
        }
        return pass_rate + 1e-9 >= min_pass;
    }
    return SegcoreEvaluateInFilterDecision(
        sampled_ratio, segment_rows, topk, is_disk_index);
}

ExprCacheSignature
BuildExprCacheKey(const plan::FilterBitsNode& filter,
                  QueryContext* query_context) {
    // Keep the excluded-row whole-filter bitmap distinct from predicate
    // bitmaps in the indexed (base) and raw (domains 1/2) leaf caches.
    auto key = filter.filter()->CacheSignature().Derive(3);
    if (query_context != nullptr) {
        auto schema = query_context->get_read_schema();
        if (schema->get_ttl_field_id().has_value()) {
            key = key.Derive(schema->get_ttl_field_id()->get())
                      .Derive(query_context->get_entity_ttl_physical_time_us());
        }
    }
    return key;
}

}  // namespace

bool
ConvertPredicateToFilteredBitset(TargetBitmapView data,
                                 TargetBitmapView valid,
                                 const size_t size) {
    // FilterBitsNode outputs a filtered-row bitset: 1 means excluded. A SQL-style
    // predicate passes only when it is definitely TRUE, so UNKNOWN/NULL must be
    // excluded together with FALSE.
    if (valid.all()) {
        data.flip();
        return true;
    }

    data.inplace_and(valid, size);
    data.flip();
    valid.set();
    return false;
}

// A complete column starts on a word boundary. Fold UNKNOWN into the
// exclusion mask without scanning for all-valid or materializing validity.
void
ConvertPredicateToFilteredBitset(ColumnVector& column) {
    TargetBitmapView data(column.MutableRawData(), column.size());
    if (column.GetValidityKind() == ValidityKind::AllValid) {
        data.flip();
        return;
    }
    for (size_t i = 0; i < data.size_in_elements(); ++i) {
        data.data()[i] = ~(data.data()[i] & column.ValidityWord(i));
    }
    column.SetValidity({ValidityKind::AllValid});
}

PhyFilterBitsNode::PhyFilterBitsNode(
    int32_t operator_id,
    DriverContext* driverctx,
    const std::shared_ptr<const plan::FilterBitsNode>& filter)
    : Operator(driverctx,
               filter->output_type(),
               operator_id,
               filter->id(),
               "PhyFilterBitsNode"),
      filter_node_(filter),
      filter_expr_(filter->filter()) {
    ExecContext* exec_context = operator_context_->get_exec_context();
    query_context_ = exec_context->get_query_context();
    need_process_rows_ = query_context_->get_active_count();
    num_processed_rows_ = 0;

    if (!query_context_->get_search_info().in_filter_execution) {
        EnsureSequentialExprSetInitialized();
    }
}

void
PhyFilterBitsNode::EnsureSequentialExprSetInitialized() {
    if (exprs_ != nullptr || filter_expr_ == nullptr) {
        return;
    }
    ExecContext* exec_context = operator_context_->get_exec_context();
    std::vector<expr::TypedExprPtr> filters;
    filters.emplace_back(filter_expr_);
    // This operator folds UNKNOWN predicate rows into the excluded set
    // (ConvertPredicateToFilteredBitset), i.e. it is a null-rejecting
    // consumer: let conjunctions in the predicate tree drop UNKNOWN rows
    // from their active sets early.
    exprs_ = std::make_unique<ExprSet>(
        filters, exec_context, /*null_rejecting=*/true);

    enable_expr_cache_ = query_context_->get_enable_expr_cache();
    if (enable_expr_cache_ && filter_node_ != nullptr) {
        const bool cache_setup_completed = RunExprCacheBestEffort([&]() {
            // Only cache the predicate result when EVERY expression in it is
            // cacheable. A bloom_match subtree is non-cacheable (its slim
            // ToString cache key cannot distinguish distinct filter blobs),
            // and that propagates up, so a predicate containing bloom_match is
            // never cached and can never reuse another query's bitmap.
            for (const auto& e : exprs_->exprs()) {
                if (e && !e->IsCacheable()) {
                    enable_expr_cache_ = false;
                    break;
                }
            }
            if (enable_expr_cache_) {
                expr_cache_key_ =
                    BuildExprCacheKey(*filter_node_, query_context_);
            }
        });
        if (!cache_setup_completed) {
            enable_expr_cache_ = false;
            expr_cache_key_.reset();
        }
    }
}

void
PhyFilterBitsNode::EnsureDeferredFilterAdmitted() {
    if (deferred_admission_checked_) {
        return;
    }
    deferred_admission_checked_ = true;
    milvus::exec::checkCancellation(query_context_);

    const auto* placeholders = query_context_->get_placeholder_group();
    const auto& info = query_context_->get_search_info();
    if (placeholders == nullptr || !info.in_filter_execution) {
        EnsureSequentialExprSetInitialized();
        return;
    }

    constexpr int32_t kDefaultExplicitSampleRows = 24;
    const bool is_explicit_hint = (info.auto_in_filter_sample_rows <= 0 &&
                                   !info.in_filter_probe_cfg_.has_probe_cfg);
    InFilterProbeConfig cfg = info.in_filter_probe_cfg_;
    if (info.auto_in_filter_sample_rows > 0 && !cfg.has_probe_cfg) {
        cfg.sample_rows = info.auto_in_filter_sample_rows;
    } else if (cfg.sample_rows <= 0) {
        cfg.sample_rows = kDefaultExplicitSampleRows;
    }

    const auto schema = query_context_->get_read_schema();
    const auto vec_type = (*schema)[info.field_id_].get_data_type();
    const bool supported_vec_type = vec_type == DataType::VECTOR_FLOAT ||
                                    vec_type == DataType::VECTOR_FLOAT16 ||
                                    vec_type == DataType::VECTOR_BFLOAT16 ||
                                    vec_type == DataType::VECTOR_INT8;
    auto* segment = query_context_->get_segment();
    const bool preconditions_ok =
        query_context_->offset_predicate == nullptr && need_process_rows_ > 0 &&
        segment != nullptr && segment->type() == SegmentType::Sealed &&
        placeholders->size() == 1 && !placeholders->front().element_level_ &&
        !schema->get_ttl_field_id().has_value() && supported_vec_type &&
        !info.iterative_filter_execution &&
        !info.iterator_v2_info_.has_value() &&
        info.group_by_field_ids_.empty() && !info.materialized_view_involved &&
        filter_expr_ != nullptr;

    if (!preconditions_ok) {
        EnsureSequentialExprSetInitialized();
        return;
    }

    bool is_disk_index = false;
    if (!segment->SupportsFilterStrategy(query_context_->get_op_context(),
                                         info.field_id_,
                                         FilterStrategy::In,
                                         &is_disk_index)) {
        EnsureSequentialExprSetInitialized();
        return;
    }

    auto maybe_log_probe = [&](bool all_at_once,
                               bool heavy_leaf,
                               bool cache_hit,
                               bool cold_clamped,
                               int64_t sampled_rows,
                               int64_t sampled_blocks,
                               int64_t accepted_rows,
                               double sampled_ratio,
                               double compile_us,
                               double probe_eval_us,
                               double extrap_pre_us,
                               const char* decision,
                               double actual_ratio,
                               double actual_pre_us) {
        const bool should_log =
            cfg.shadow_audit || (cfg.log_every_n > 0 &&
                                 ((++g_in_filter_probe_seq) %
                                      static_cast<uint64_t>(cfg.log_every_n) ==
                                  0));
        if (!should_log) {
            return;
        }
        LOG_INFO(
            "[in_filter_probe] arch={} seg={} rows={} topk={} disk={} "
            "all_at_once={} heavy_leaf={} cache_hit={} mode={} req_rows={} "
            "sampled_rows={} blocks={} cold_clamped={} accepted={} "
            "sampled_ratio={:.6f} compile_us={:.2f} probe_eval_us={:.2f} "
            "extrap_pre_us={:.2f} decision={} actual_ratio={:.6f} "
            "actual_pre_us={:.2f}",
            kInFilterProbeArch,
            segment->get_segment_id(),
            need_process_rows_,
            info.topk_,
            is_disk_index ? 1 : 0,
            all_at_once ? 1 : 0,
            heavy_leaf ? 1 : 0,
            cache_hit ? 1 : 0,
            InFilterSampleModeName(cfg.sample_mode),
            cfg.sample_rows,
            sampled_rows,
            sampled_blocks,
            cold_clamped ? 1 : 0,
            accepted_rows,
            sampled_ratio,
            compile_us,
            probe_eval_us,
            extrap_pre_us,
            decision,
            actual_ratio,
            actual_pre_us);
    };

    // Optional ExprResCache short-circuit: if a full-segment bitset is already
    // resident in process cache, reuse it directly on Pre-Filter (~2 us).
    if (!cfg.shadow_audit && cfg.expr_cache_short_circuit &&
        filter_node_ != nullptr && query_context_->get_enable_expr_cache() &&
        ExprResCacheManager::IsEnabled() &&
        ExprCacheHelper::HasCacheIdentity(
            segment, query_context_->get_read_snapshot().get())) {
        RowVectorPtr hit_output;
        RunExprCacheBestEffort([&]() {
            auto sig = BuildExprCacheKey(*filter_node_, query_context_);
            auto key = ExprCacheHelper::MakeKey(
                segment, query_context_->get_read_snapshot().get(), sig);
            ExprResCacheManager::Value cached;
            cached.active_count = need_process_rows_;
            if (!ExprResCacheManager::Instance().Get(key, cached) ||
                cached.result == nullptr || cached.valid_result == nullptr ||
                cached.result->size() != need_process_rows_) {
                return;
            }
            std::vector<VectorPtr> col_res;
            col_res.push_back(ExprCacheHelper::MoveToColumn(
                cached.result, cached.valid_result));
            hit_output = std::make_shared<RowVector>(std::move(col_res));
        });
        if (hit_output != nullptr) {
            MarkFeature(
                query_context_->get_plan_options().feature_recorder.get(),
                FeatureBit::ExprCacheHit);
            pre_ready_output_ = std::move(hit_output);
            maybe_log_probe(false,
                            false,
                            true,
                            false,
                            0,
                            0,
                            0,
                            -1.0,
                            0.0,
                            0.0,
                            0.0,
                            "pre_cache_hit",
                            -1.0,
                            0.0);
            return;
        }
    }

    auto commit_deferred = [&](std::shared_ptr<OffsetPredicate> pred,
                               double sampled_ratio) {
        if (sampled_ratio >= 0.0) {
            pred->SetEstimatedFilterRatio(
                static_cast<float>(std::clamp(sampled_ratio, 0.0, 1.0)));
        }
        query_context_->offset_predicate = std::move(pred);
        enable_expr_cache_ = false;
        expr_cache_key_.reset();
        probed_pre_bitset_ = TargetBitmap{};
        probed_pre_valid_bitset_ = TargetBitmap{};
        probed_rows_ = 0;
        if (exprs_ != nullptr) {
            exprs_->Clear();
        }
    };

    auto run_full_pre_for_shadow_audit = [&](double existing_probe_us,
                                             double* out_actual_ratio,
                                             double* out_actual_pre_us) {
        const auto t_pre0 = std::chrono::steady_clock::now();
        EnsureSequentialExprSetInitialized();
        EvalCtx eval_ctx(operator_context_->get_exec_context());
        if (probed_rows_ == 0 && exprs_->CanExecuteAllAtOnce()) {
            exprs_->SetExecuteAllAtOnce();
            exprs_->Eval(0, 1, true, eval_ctx, results_);
            auto col_vec = std::dynamic_pointer_cast<ColumnVector>(results_[0]);
            AssertInfo(col_vec && col_vec->IsBitmap(),
                       "PhyFilterBitsNode shadow result should be bitmap");
            ConvertPredicateToFilteredBitset(*col_vec);
            TargetBitmapView view(col_vec->GetRawData(), col_vec->size());
            *out_actual_pre_us = std::chrono::duration<double, std::micro>(
                                     std::chrono::steady_clock::now() - t_pre0)
                                     .count();
            *out_actual_ratio = view.size() > 0
                                    ? static_cast<double>(view.count()) /
                                          static_cast<double>(view.size())
                                    : 0.0;
            std::vector<VectorPtr> col_res;
            col_res.push_back(std::move(results_[0]));
            pre_ready_output_ = std::make_shared<RowVector>(std::move(col_res));
            return;
        }
        TargetBitmap bitset = std::move(probed_pre_bitset_);
        TargetBitmap valid_bitset = std::move(probed_pre_valid_bitset_);
        int64_t done = probed_rows_;
        probed_rows_ = 0;
        while (done < need_process_rows_) {
            exprs_->Eval(0, 1, true, eval_ctx, results_);
            auto col_vec = std::dynamic_pointer_cast<ColumnVector>(results_[0]);
            AssertInfo(col_vec && col_vec->IsBitmap(),
                       "PhyFilterBitsNode shadow chunk should be bitmap");
            auto sz = col_vec->size();
            TargetBitmapView view(col_vec->GetRawData(), sz);
            bitset.append(view);
            TargetBitmapView valid_view(col_vec->GetValidRawData(), sz);
            valid_bitset.append(valid_view);
            done += sz;
        }
        TargetBitmapView b_view(bitset);
        TargetBitmapView v_view(valid_bitset);
        ConvertPredicateToFilteredBitset(b_view, v_view, bitset.size());
        const double rem_us = std::chrono::duration<double, std::micro>(
                                  std::chrono::steady_clock::now() - t_pre0)
                                  .count();
        *out_actual_pre_us = existing_probe_us + rem_us;
        *out_actual_ratio = b_view.size() > 0
                                ? static_cast<double>(b_view.count()) /
                                      static_cast<double>(b_view.size())
                                : 0.0;
        std::vector<VectorPtr> col_res;
        col_res.push_back(std::make_shared<ColumnVector>(
            std::move(bitset), std::move(valid_bitset)));
        pre_ready_output_ = std::make_shared<RowVector>(std::move(col_res));
    };

    bool all_at_once = false;
    bool heavy_leaf = false;
    bool cold_clamped = false;
    int64_t sampled_rows = 0;
    int64_t sampled_blocks = 0;
    int64_t accepted_rows = 0;
    double sampled_ratio = -1.0;
    double compile_us = 0.0;
    double probe_eval_us = 0.0;
    double extrap_pre_us = 0.0;
    const char* decision = "pre_fallback";
    std::shared_ptr<OffsetPredicate> pred;

    if (cfg.sample_mode == InFilterSampleMode::SeqFirstBatch) {
        const auto t_c0 = std::chrono::steady_clock::now();
        EnsureSequentialExprSetInitialized();
        compile_us = std::chrono::duration<double, std::micro>(
                         std::chrono::steady_clock::now() - t_c0)
                         .count();
        all_at_once = exprs_->CanExecuteAllAtOnce();
        if (all_at_once) {
            decision = "pre_all_at_once";
        } else {
            heavy_leaf = true;
            const int64_t target_rows = std::min<int64_t>(
                std::clamp<int64_t>(cfg.sample_rows, 1, 65536),
                need_process_rows_);
            EvalCtx eval_ctx(operator_context_->get_exec_context());
            probed_pre_bitset_ = TargetBitmap{};
            probed_pre_valid_bitset_ = TargetBitmap{};
            probed_rows_ = 0;
            const auto t_e0 = std::chrono::steady_clock::now();
            while (probed_rows_ < target_rows &&
                   probed_rows_ < need_process_rows_) {
                exprs_->Eval(0, 1, true, eval_ctx, results_);
                auto col_vec =
                    std::dynamic_pointer_cast<ColumnVector>(results_[0]);
                AssertInfo(col_vec && col_vec->IsBitmap(),
                           "PhyFilterBitsNode seq probe should be bitmap");
                const auto sz = col_vec->size();
                TargetBitmapView view(col_vec->GetRawData(), sz);
                TargetBitmapView valid_view(col_vec->GetValidRawData(), sz);
                for (size_t i = 0; i < sz; ++i) {
                    if (valid_view[i] && view[i]) {
                        ++accepted_rows;
                    }
                }
                probed_pre_bitset_.append(view);
                probed_pre_valid_bitset_.append(valid_view);
                probed_rows_ += static_cast<int64_t>(sz);
                ++sampled_blocks;
            }
            probe_eval_us = std::chrono::duration<double, std::micro>(
                                std::chrono::steady_clock::now() - t_e0)
                                .count();
            sampled_rows = probed_rows_;
            if (sampled_rows > 0) {
                sampled_ratio = 1.0 - static_cast<double>(accepted_rows) /
                                          static_cast<double>(sampled_rows);
                extrap_pre_us =
                    probe_eval_us * (static_cast<double>(need_process_rows_) /
                                     static_cast<double>(sampled_rows));
            }
            if (sampled_rows <= 0) {
                decision = "pre_empty_sample";
            } else if (!is_explicit_hint && cfg.max_sample_eval_us > 0.0 &&
                       probe_eval_us > cfg.max_sample_eval_us) {
                decision = "pre_circuit_break";
            } else if (!is_explicit_hint && cfg.min_extrapolated_pre_us > 0.0 &&
                       extrap_pre_us < cfg.min_extrapolated_pre_us) {
                decision = "pre_fast_cost";
            } else if (!is_explicit_hint &&
                       !EvaluateFilterRatioGate(cfg,
                                                sampled_ratio,
                                                need_process_rows_,
                                                info.topk_,
                                                is_disk_index)) {
                decision = "pre_high_ratio";
            } else {
                pred = std::make_shared<OffsetPredicate>(filter_expr_,
                                                         query_context_);
                if (pred->IsAdmissibleForExplicitInFilter()) {
                    decision = "in_filter";
                } else {
                    decision = "pre_not_offset_capable";
                    pred.reset();
                }
            }
        }
    } else {
        pred = std::make_shared<OffsetPredicate>(filter_expr_, query_context_);
        const bool require_heavy =
            !is_explicit_hint && !cfg.ignore_heavy_leaf_gate;
        const auto sres = pred->ProbeWithConfig(cfg, require_heavy);
        heavy_leaf = sres.has_heavy_leaf;
        cold_clamped = sres.cold_clamped;
        sampled_rows = sres.sampled_rows;
        sampled_blocks = sres.sampled_blocks;
        accepted_rows = sres.accepted_rows;
        sampled_ratio = sres.sampled_ratio;
        compile_us = sres.compile_us;
        probe_eval_us = sres.probe_eval_us;
        if (sampled_rows > 0) {
            extrap_pre_us =
                probe_eval_us * (static_cast<double>(need_process_rows_) /
                                 static_cast<double>(sampled_rows));
        }
        if (!sres.worker_admissible || sampled_rows <= 0) {
            decision = (!sres.has_heavy_leaf && require_heavy)
                           ? "pre_no_heavy_leaf"
                           : "pre_not_offset_capable";
            pred.reset();
        } else if (is_explicit_hint) {
            decision = "in_filter";
        } else if (cfg.max_sample_eval_us > 0.0 &&
                   probe_eval_us > cfg.max_sample_eval_us) {
            decision = "pre_circuit_break";
            pred.reset();
        } else if (cfg.min_extrapolated_pre_us > 0.0 &&
                   extrap_pre_us < cfg.min_extrapolated_pre_us) {
            decision = "pre_fast_cost";
            pred.reset();
        } else if (!EvaluateFilterRatioGate(cfg,
                                            sampled_ratio,
                                            need_process_rows_,
                                            info.topk_,
                                            is_disk_index)) {
            decision = "pre_high_ratio";
            pred.reset();
        } else {
            decision = "in_filter";
        }
    }

    if (cfg.shadow_audit) {
        double actual_ratio = -1.0;
        double actual_pre_us = 0.0;
        const double existing_us =
            (cfg.sample_mode == InFilterSampleMode::SeqFirstBatch &&
             probed_rows_ > 0)
                ? probe_eval_us
                : 0.0;
        run_full_pre_for_shadow_audit(
            existing_us, &actual_ratio, &actual_pre_us);
        maybe_log_probe(all_at_once,
                        heavy_leaf,
                        false,
                        cold_clamped,
                        sampled_rows,
                        sampled_blocks,
                        accepted_rows,
                        sampled_ratio,
                        compile_us,
                        probe_eval_us,
                        extrap_pre_us,
                        decision,
                        actual_ratio,
                        actual_pre_us);
        return;
    }

    maybe_log_probe(all_at_once,
                    heavy_leaf,
                    false,
                    cold_clamped,
                    sampled_rows,
                    sampled_blocks,
                    accepted_rows,
                    sampled_ratio,
                    compile_us,
                    probe_eval_us,
                    extrap_pre_us,
                    decision,
                    -1.0,
                    -1.0);

    if (pred != nullptr && std::string_view(decision) == "in_filter") {
        commit_deferred(std::move(pred), sampled_ratio);
        return;
    }

    EnsureSequentialExprSetInitialized();
}

void
PhyFilterBitsNode::PrefetchAsync(
    const std::shared_ptr<folly::CPUThreadPoolExecutor> prefetch_pool) {
    const auto& info = query_context_->get_search_info();
    if (info.in_filter_execution && !info.in_filter_probe_cfg_.shadow_audit &&
        info.in_filter_probe_cfg_.sample_mode !=
            InFilterSampleMode::SeqFirstBatch) {
        try {
            EnsureDeferredFilterAdmitted();
        } catch (...) {
            deferred_admission_checked_ = false;
            return;
        }
    }
    if (query_context_->offset_predicate == nullptr &&
        pre_ready_output_ == nullptr && exprs_ != nullptr) {
        exprs_->PrefetchAsync(prefetch_pool);
    }
}

void
PhyFilterBitsNode::AddInput(RowVectorPtr& input) {
    input_ = std::move(input);
}

bool
PhyFilterBitsNode::AllInputProcessed() {
    if (num_processed_rows_ == need_process_rows_) {
        input_ = nullptr;
        return true;
    }
    return false;
}

bool
PhyFilterBitsNode::IsFinished() {
    return AllInputProcessed();
}

RowVectorPtr
PhyFilterBitsNode::GetOutput() {
    milvus::exec::checkCancellation(query_context_);

    if (AllInputProcessed()) {
        return nullptr;
    }

    EnsureDeferredFilterAdmitted();

    if (pre_ready_output_ != nullptr) {
        num_processed_rows_ = need_process_rows_;
        return std::move(pre_ready_output_);
    }

    if (query_context_->offset_predicate != nullptr) {
        // Leave the visibility mask to the normal MVCC operator.
        num_processed_rows_ = need_process_rows_;
        return std::make_shared<RowVector>(
            std::vector<VectorPtr>{std::make_shared<ColumnVector>(
                TargetBitmap(need_process_rows_),
                TargetBitmap(need_process_rows_, true))});
    }
    tracer::AutoSpan span(
        "PhyFilterBitsNode::Execute", tracer::GetRootSpan(), true);
    const bool recording =
        tracer::IsTraceEnabled() && span.GetSpan()->IsRecording();
    if (recording) {
        span.SetAttribute("input_rows", need_process_rows_);
        span.SetAttribute("cache_hit", false);
        if (const auto* segment = query_context_->get_segment()) {
            span.SetAttribute("segment_id", segment->get_segment_id());
        }
    }
    const auto record_result = [&](TargetBitmapView filtered,
                                   double scalar_work_us,
                                   double prefetch_wait_us) {
        if (recording) {
            // The bitmap marks excluded rows, including UNKNOWN predicate
            // results. Injected TTL predicates are included; downstream
            // MVCC/delete visibility has not been applied yet.
            span.SetAttribute(
                "passed_rows",
                static_cast<int64_t>(filtered.size() - filtered.count()));
            span.SetAttribute("filter_scalar_work_us", scalar_work_us);
            span.SetAttribute("prefetch_wait_us", prefetch_wait_us);
        }
    };

    // Cache read: Stage 2 of two-stage search reuses the bitset cached by Stage 1.
    // Cache lives in the process-level ExprResCacheManager keyed by
    // (segment_id, snapshot generation, signature + dynamic filter context), so
    // cross-query reuse is automatic only when the effective predicate matches.
    auto* cache_segment = query_context_->get_segment();
    const bool can_use_cache =
        enable_expr_cache_ && expr_cache_key_.has_value() &&
        ExprCacheHelper::HasCacheIdentity(
            cache_segment, query_context_->get_read_snapshot().get()) &&
        cache_segment->type() == SegmentType::Sealed &&
        ExprResCacheManager::IsEnabled();
    if (can_use_cache && probed_rows_ == 0) {
        RowVectorPtr cached_output;
        RunExprCacheBestEffort([&]() {
            auto key = ExprCacheHelper::MakeKey(
                cache_segment,
                query_context_->get_read_snapshot().get(),
                *expr_cache_key_);
            ExprResCacheManager::Value cached;
            cached.active_count = need_process_rows_;
            if (!ExprResCacheManager::Instance().Get(key, cached) ||
                cached.result == nullptr || cached.valid_result == nullptr ||
                cached.result->size() != need_process_rows_) {
                return;
            }

            std::vector<VectorPtr> col_res;
            // Get returns a private pair. Keep its lease with the returned
            // column while moving the bitmaps instead of cloning them again.
            col_res.push_back(ExprCacheHelper::MoveToColumn(
                cached.result, cached.valid_result));
            cached_output = std::make_shared<RowVector>(std::move(col_res));
            num_processed_rows_ = need_process_rows_;
        });
        if (cached_output != nullptr) {
            MarkFeature(
                query_context_->get_plan_options().feature_recorder.get(),
                FeatureBit::ExprCacheHit);
            if (recording) {
                span.SetAttribute("cache_hit", true);
                const auto cached = std::static_pointer_cast<ColumnVector>(
                    cached_output->child(0));
                record_result(
                    TargetBitmapView(cached->GetRawData(), cached->size()),
                    0.0,
                    0.0);
            }
            return cached_output;
        }
    }

    const auto scalar_start = std::chrono::steady_clock::now();
    const auto record_evaluation = [&](TargetBitmapView filtered) {
        const auto elapsed_us =
            std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - scalar_start)
                .count();
        const double wait_us = exprs_->expr(0)->PrefetchWaitMicros();
        const double scalar_us = std::max(0.0, elapsed_us - wait_us);
        milvus::monitor::internal_core_search_latency_scalar.Observe(scalar_us /
                                                                     1000);
        record_result(filtered, scalar_us, wait_us);
    };

    EvalCtx eval_ctx(operator_context_->get_exec_context());

    TargetBitmap bitset;
    TargetBitmap valid_bitset;
    if (probed_rows_ > 0) {
        bitset = std::move(probed_pre_bitset_);
        valid_bitset = std::move(probed_pre_valid_bitset_);
        num_processed_rows_ = probed_rows_;
        probed_rows_ = 0;
    }

    // optimization: if all expressions can be executed at once,
    // execute in a single pass and flip in-place to avoid bitmap copies.
    if (num_processed_rows_ == 0 && exprs_->CanExecuteAllAtOnce()) {
        tracer::AddEvent("expr_execute_all_at_once");
        exprs_->SetExecuteAllAtOnce();

        exprs_->Eval(0, 1, true, eval_ctx, results_);
        AssertInfo(results_.size() == 1 && results_[0] != nullptr,
                   "PhyFilterBitsNode result size should be size one and not "
                   "be nullptr");
        auto col_vec = std::dynamic_pointer_cast<ColumnVector>(results_[0]);
        AssertInfo(col_vec && col_vec->IsBitmap(),
                   "PhyFilterBitsNode result should be bitmap ColumnVector");

        auto col_vec_size = col_vec->size();
        TargetBitmapView view(col_vec->GetRawData(), col_vec_size);
        ConvertPredicateToFilteredBitset(*col_vec);
        num_processed_rows_ = col_vec_size;

        AssertInfo(col_vec_size == need_process_rows_,
                   "bitset size: {}, need_process_rows_: {}",
                   col_vec_size,
                   need_process_rows_);

        if (can_use_cache) {
            RunExprCacheBestEffort([&]() {
                auto key = ExprCacheHelper::MakeKey(
                    cache_segment,
                    query_context_->get_read_snapshot().get(),
                    *expr_cache_key_);
                ExprResCacheManager::Value v;
                v.result = std::make_shared<TargetBitmap>(view);
                v.valid_result =
                    std::make_shared<TargetBitmap>(col_vec_size, true);
                v.active_count = need_process_rows_;
                ExprResCacheManager::Instance().Put(key, v);
            });
        }

        std::vector<VectorPtr> col_res;
        col_res.push_back(std::move(results_[0]));

        record_evaluation(view);

        return std::make_shared<RowVector>(std::move(col_res));
    }

    while (num_processed_rows_ < need_process_rows_) {
        exprs_->Eval(0, 1, true, eval_ctx, results_);

        AssertInfo(results_.size() == 1 && results_[0] != nullptr,
                   "PhyFilterBitsNode result size should be size one and not "
                   "be nullptr");

        if (auto col_vec =
                std::dynamic_pointer_cast<ColumnVector>(results_[0])) {
            if (col_vec->IsBitmap()) {
                auto col_vec_size = col_vec->size();
                TargetBitmapView view(col_vec->GetRawData(), col_vec_size);
                bitset.append(view);
                TargetBitmapView valid_view(col_vec->GetValidRawData(),
                                            col_vec_size);
                valid_bitset.append(valid_view);
                num_processed_rows_ += col_vec_size;
            } else {
                ThrowInfo(UnexpectedError,
                          "PhyFilterBitsNode result should be bitmap");
            }
        } else {
            ThrowInfo(UnexpectedError,
                      "PhyFilterBitsNode result should be ColumnVector");
        }
    }
    TargetBitmapView bitset_view(bitset);
    TargetBitmapView valid_bitset_view(valid_bitset);
    ConvertPredicateToFilteredBitset(
        bitset_view, valid_bitset_view, bitset.size());

    AssertInfo(bitset.size() == need_process_rows_,
               "bitset size: {}, need_process_rows_: {}",
               bitset.size(),
               need_process_rows_);
    Assert(valid_bitset.size() == need_process_rows_);

    // Cache write: clone bitset into ExprResCacheManager — Stage 1 of two-stage
    // search. Must clone before move since Stage 1 still owns the bitset for
    // the ColumnVector return value below.
    if (can_use_cache) {
        RunExprCacheBestEffort([&]() {
            auto key = ExprCacheHelper::MakeKey(
                cache_segment,
                query_context_->get_read_snapshot().get(),
                *expr_cache_key_);
            ExprResCacheManager::Value v;
            v.result = std::make_shared<TargetBitmap>(bitset.clone());
            v.valid_result =
                std::make_shared<TargetBitmap>(valid_bitset.clone());
            v.active_count = need_process_rows_;
            ExprResCacheManager::Instance().Put(key, v);
        });
    }

    // num_processed_rows_ = need_process_rows_;
    std::vector<VectorPtr> col_res;
    col_res.push_back(std::make_shared<ColumnVector>(std::move(bitset),
                                                     std::move(valid_bitset)));
    record_evaluation(bitset_view);

    return std::make_shared<RowVector>(std::move(col_res));
}

}  // namespace exec
}  // namespace milvus
