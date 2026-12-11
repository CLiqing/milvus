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

#include "exec/expression/OffsetPredicate.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <vector>

#include "exec/expression/Expr.h"
#include "log/Log.h"

namespace milvus::exec {
namespace {
void
BindOffsetInputRecursive(Expr* expr) {
    if (expr == nullptr) {
        return;
    }
    expr->SetHasOffsetInput(true);
    for (const auto& child : expr->GetInputsRef()) {
        BindOffsetInputRecursive(child.get());
    }
}

const char*
ExecPathName(ExprExecPath path, bool linear_index) {
    switch (path) {
        case ExprExecPath::RawData:
            return "RawData";
        case ExprExecPath::ScalarIndex:
            return linear_index ? "ScalarIndex(Linear)" : "ScalarIndex";
        case ExprExecPath::PkIndex:
            return "PkIndex";
        case ExprExecPath::TextIndex:
            return "TextIndex";
        case ExprExecPath::JsonStats:
            return "JsonStats";
    }
    return "Unknown";
}

// Inspects an un-decorated physical expression tree BEFORE has_offset_input_
// is bound (so NGRAM and other non-offset-capable indexes are still detected as
// ScalarIndex rather than downgraded to RawData). Every leaf must be a
// SegmentExpr supporting random offset evaluation; *has_heavy_leaf records
// whether at least one leaf would execute as RawData or a linear-scan index.
bool
InspectOffsetPredicateTree(Expr* expr,
                           bool* has_heavy_leaf,
                           std::string* exec_paths) {
    if (expr == nullptr) {
        return false;
    }
    if (const auto* seg_expr = dynamic_cast<const SegmentExpr*>(expr);
        seg_expr != nullptr) {
        const auto path = seg_expr->GetExecPath();
        const bool is_linear = (path == ExprExecPath::ScalarIndex &&
                                seg_expr->IsLinearScanScalarIndexPath());
        if (exec_paths != nullptr) {
            if (!exec_paths->empty()) {
                exec_paths->push_back('+');
            }
            exec_paths->append(ExecPathName(path, is_linear));
        }
        if (!seg_expr->CanEvaluateByOffsets()) {
            return false;
        }
        if (has_heavy_leaf != nullptr && seg_expr->IsHeavyScanForIterative()) {
            *has_heavy_leaf = true;
        }
        return true;
    }
    const auto& children = expr->GetInputsRef();
    if (children.empty()) {
        return false;
    }
    for (const auto& child : children) {
        if (!InspectOffsetPredicateTree(
                child.get(), has_heavy_leaf, exec_paths)) {
            return false;
        }
    }
    return true;
}
}  // namespace

using EvalStatus = knowhere::CandidateEvalStatus;

struct OffsetPredicate::Worker {
    explicit Worker(const OffsetPredicate& owner)
        : owner(owner),
          query(owner.query_->MakeOffsetContext()),
          ctx(query.get()),
          root(CompileExpression(owner.predicate_, query.get(), {}, false)) {
    }

    void
    FinalizeForOffsetEval() {
        BindOffsetInputRecursive(root.get());
        root->MarkNullRejecting();
    }

    // Compile a task-private physical root directly without RawExprCacheAdapter:
    // sequential filter-cache and batch-LIKE rewrites for a full scan do not
    // apply to arbitrary candidate row offsets.
    const OffsetPredicate& owner;
    std::unique_ptr<QueryContext> query;
    ExecContext ctx;
    ExprPtr root;
    OffsetVector offsets;
    std::vector<size_t> lanes;
};

OffsetPredicate::OffsetPredicate(expr::TypedExprPtr predicate,
                                 QueryContext* query)
    : predicate_(std::move(predicate)), query_(query) {
    view_.row_count = query_->get_active_count();
    view_.context = this;
    view_.create_worker = [](const void* ctx, void** out) noexcept {
        if (out == nullptr || ctx == nullptr) {
            return EvalStatus::InvalidArgument;
        }
        *out = nullptr;
        const auto& owner = *static_cast<const OffsetPredicate*>(ctx);
        try {
            {
                std::lock_guard lock(owner.mutex_);
                if (owner.prebuilt_worker_ != nullptr) {
                    *out = owner.prebuilt_worker_.release();
                    return EvalStatus::Success;
                }
            }
            auto worker = owner.BuildValidatedWorker(false);
            AssertInfo(worker != nullptr, "offset predicate is not supported");
            *out = worker.release();
            return EvalStatus::Success;
        } catch (...) {
            owner.CaptureFailure();
            return EvalStatus::Failed;
        }
    };
    view_.destroy_worker = [](void* worker) noexcept {
        delete static_cast<Worker*>(worker);
    };
    view_.eval_batch = [](void* state,
                          const int32_t* ids,
                          size_t count,
                          const uint64_t* active,
                          uint64_t* accepted) noexcept {
        if (state == nullptr || (ids == nullptr && count != 0) ||
            (accepted == nullptr && count != 0) ||
            count > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            return EvalStatus::InvalidArgument;
        }
        auto& worker = *static_cast<Worker*>(state);
        try {
            checkCancellation(worker.query.get());
            worker.offsets.clear();
            worker.lanes.clear();
            std::fill_n(accepted, (count + 63) / 64, uint64_t{0});
            for (size_t i = 0; i < count; ++i) {
                if (active != nullptr &&
                    ((active[i / 64] >> (i % 64)) & uint64_t{1}) == 0) {
                    continue;
                }
                if (ids[i] < 0 || static_cast<size_t>(ids[i]) >=
                                      worker.owner.view_.row_count) {
                    return EvalStatus::InvalidArgument;
                }
                worker.offsets.push_back(ids[i]);
                if (active != nullptr) {
                    worker.lanes.push_back(i);
                }
            }
            if (worker.offsets.empty()) {
                return EvalStatus::Success;
            }
            EvalCtx eval(&worker.ctx, &worker.offsets);
            VectorPtr result;
            worker.root->Eval(eval, result);
            auto column = std::dynamic_pointer_cast<ColumnVector>(result);
            AssertInfo(
                column != nullptr && column->IsBitmap() &&
                    column->size() == worker.offsets.size(),
                "offset predicate must produce one boolean per input row");
            TargetBitmapView truth(column->GetRawData(), column->size());
            TargetBitmapView valid(column->GetValidRawData(), column->size());
            for (size_t i = 0; i < worker.offsets.size(); ++i) {
                if (valid[i] && truth[i]) {
                    const auto lane = active != nullptr ? worker.lanes[i] : i;
                    accepted[lane / 64] |= uint64_t{1} << (lane % 64);
                }
            }
            return EvalStatus::Success;
        } catch (...) {
            worker.owner.CaptureFailure();
            return EvalStatus::Failed;
        }
    };
}

OffsetPredicate::~OffsetPredicate() = default;

std::unique_ptr<OffsetPredicate::Worker>
OffsetPredicate::BuildValidatedWorker(bool require_heavy_scan,
                                      std::string* out_exec_paths) const {
    if (query_ == nullptr) {
        return nullptr;
    }
    const auto active = query_->get_active_count();
    const auto* segment = query_->get_segment();
    if (segment == nullptr || active <= 0 ||
        active > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        return nullptr;
    }
    const auto seg_id = segment->get_segment_id();
    auto worker = std::make_unique<Worker>(*this);
    if (worker->root == nullptr || !worker->root->SupportOffsetInput()) {
        LOG_DEBUG(
            "[iterative_sample] segment_id={} active_rows={} "
            "require_heavy_scan={} decision=rejected "
            "reason=offset_input_unsupported",
            seg_id,
            active,
            require_heavy_scan);
        return nullptr;
    }
    bool has_heavy_leaf = false;
    std::string exec_paths;
    if (!InspectOffsetPredicateTree(
            worker->root.get(), &has_heavy_leaf, &exec_paths)) {
        if (out_exec_paths != nullptr) {
            *out_exec_paths = exec_paths;
        }
        LOG_DEBUG(
            "[iterative_sample] segment_id={} active_rows={} "
            "require_heavy_scan={} exec_paths={} decision=rejected "
            "reason=cannot_eval_by_offsets",
            seg_id,
            active,
            require_heavy_scan,
            exec_paths.empty() ? "none" : exec_paths);
        return nullptr;
    }
    if (out_exec_paths != nullptr) {
        *out_exec_paths = exec_paths;
    }
    if (require_heavy_scan && !has_heavy_leaf) {
        LOG_DEBUG(
            "[iterative_sample] segment_id={} active_rows={} "
            "require_heavy_scan={} exec_paths={} decision=rejected "
            "reason=no_heavy_leaf",
            seg_id,
            active,
            require_heavy_scan,
            exec_paths.empty() ? "none" : exec_paths);
        return nullptr;
    }
    worker->FinalizeForOffsetEval();
    return worker;
}

bool
OffsetPredicate::IsAdmissibleForExplicitIterative() const {
    if (query_ == nullptr) {
        return false;
    }
    checkCancellation(query_);
    auto worker = BuildValidatedWorker(/*require_heavy_scan=*/false);
    if (worker == nullptr) {
        return false;
    }
    std::lock_guard lock(mutex_);
    if (prebuilt_worker_ == nullptr) {
        prebuilt_worker_ = std::move(worker);
    }
    return true;
}

std::optional<double>
OffsetPredicate::SampleFilterRatio(int32_t requested_rows,
                                   bool require_heavy_scan) const {
    if (requested_rows <= 0 || query_ == nullptr) {
        return std::nullopt;
    }
    checkCancellation(query_);
    std::string exec_paths;
    auto worker = BuildValidatedWorker(require_heavy_scan, &exec_paths);
    if (worker == nullptr) {
        return std::nullopt;
    }

    const auto active = query_->get_active_count();
    constexpr int64_t kMaxSampleRows = 4096;
    const auto count = std::min<int64_t>(
        std::clamp<int64_t>(requested_rows, 1, kMaxSampleRows), active);
    worker->offsets.resize(static_cast<size_t>(count));
    if (count == active) {
        std::iota(worker->offsets.begin(), worker->offsets.end(), int32_t{0});
    } else {
        for (int64_t i = 0; i < count; ++i) {
            worker->offsets[static_cast<size_t>(i)] = static_cast<int32_t>(
                (i * active + active / (2 * count)) / count);
        }
    }

    EvalCtx eval(&worker->ctx, &worker->offsets);
    VectorPtr result;
    worker->root->Eval(eval, result);
    auto column = std::dynamic_pointer_cast<ColumnVector>(result);
    AssertInfo(column != nullptr && column->IsBitmap() &&
                   static_cast<int64_t>(column->size()) == count,
               "offset predicate sample must produce one boolean per row");
    TargetBitmapView truth(column->GetRawData(), column->size());
    TargetBitmapView valid(column->GetValidRawData(), column->size());
    int64_t accepted = 0;
    for (int64_t i = 0; i < count; ++i) {
        if (valid[i] && truth[i]) {
            ++accepted;
        }
    }
    const double ratio =
        1.0 - static_cast<double>(accepted) / static_cast<double>(count);
    LOG_DEBUG(
        "[iterative_sample] segment_id={} active_rows={} sample_rows={} "
        "accepted_rows={} sampled_filter_ratio={:.4f} exec_paths={}",
        query_->get_segment() ? query_->get_segment()->get_segment_id() : -1,
        active,
        count,
        accepted,
        ratio,
        exec_paths.empty() ? "none" : exec_paths);
    {
        std::lock_guard lock(mutex_);
        if (prebuilt_worker_ == nullptr) {
            prebuilt_worker_ = std::move(worker);
        }
    }
    return ratio;
}

void
OffsetPredicate::CaptureFailure() const noexcept {
    std::lock_guard lock(mutex_);
    if (failure_ == nullptr) {
        failure_ = std::current_exception();
    }
}

void
OffsetPredicate::RethrowIfFailed() const {
    std::lock_guard lock(mutex_);
    if (failure_ != nullptr) {
        std::rethrow_exception(failure_);
    }
}
}  // namespace milvus::exec
