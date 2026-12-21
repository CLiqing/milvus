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

#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>

#include "StructElementOffsets.h"
#include "common/Tracer.h"
#include "common/Types.h"
#include "nlohmann/json.hpp"

// SearchInfo is the execution layer's aggregate. Vector callers project its
// search parameters, metric, topk, and trace context into VectorSearchParams.
// Use nlohmann::json here to avoid a knowhere configuration-header dependency;
// the parameter contents still follow knowhere's search schema.

namespace milvus {

// The search-parameter blob. Same underlying type as `knowhere::Json`, named
// without the knowhere header — see the note above.
using SearchParamsJson = nlohmann::json;
enum class StrictGroupStrategy { Original, PerGroup };

enum class InFilterSampleMode : uint8_t {
    UniformStride = 0,
    SingleBlock = 1,
    MultiBlock = 2,
    SeqFirstBatch = 3,
};

inline const char*
InFilterSampleModeName(InFilterSampleMode mode) noexcept {
    switch (mode) {
        case InFilterSampleMode::SingleBlock:
            return "single_block";
        case InFilterSampleMode::MultiBlock:
            return "multi_block";
        case InFilterSampleMode::SeqFirstBatch:
            return "seq_first_batch";
        case InFilterSampleMode::UniformStride:
        default:
            return "uniform_stride";
    }
}

struct InFilterProbeConfig {
    bool has_probe_cfg{false};
    InFilterSampleMode sample_mode{InFilterSampleMode::UniformStride};
    int32_t sample_rows{24};
    int32_t sample_blocks{4};
    bool stride_jitter{false};
    bool cold_window_guard{true};
    bool expr_cache_short_circuit{true};
    bool ignore_heavy_leaf_gate{false};
    double min_extrapolated_pre_us{0.0};
    double max_sample_eval_us{0.0};
    double max_filter_ratio_override{-1.0};
    double disk_max_filter_ratio_override{-1.0};
    double topk_ratio_threshold_override{-1.0};
    int32_t log_every_n{0};
    bool shadow_audit{false};
    uint64_t jitter_seed{0};
};

struct SearchIteratorV2Info {
    std::string token = "";
    uint32_t batch_size = 0;
    std::optional<float> last_bound = std::nullopt;
    // Tie-break continuation: primary key of the last returned row, encoded as
    // INT64 -> 8-byte big-endian; VARCHAR/String -> raw bytes.
    std::optional<std::string> last_primary_key = std::nullopt;
    // milvus::DataType of the collection primary key field (INT64 or VARCHAR).
    std::optional<milvus::DataType> primary_key_type = std::nullopt;
    // Element index within the parent row for element-level (ArrayOfVector)
    // searches, used alongside last_primary_key for tie-break continuation.
    std::optional<int32_t> last_element_index = std::nullopt;
};

// Brute-force index params sourced from the collection-level index metadata at
// plan creation. Used only by brute force when a segment predates a field added
// by add_function_field, so its per-segment metadata does not carry the field.
struct BruteForceIndexParams {
    std::optional<float> bm25_k1_;
    std::optional<float> bm25_b_;
    std::optional<int64_t> minhash_lsh_band_;
    std::optional<int64_t> minhash_element_bit_width_;
};

struct SearchInfo {
    int64_t topk_{0};
    // Number of entities a strict_group_size search fills each group to.
    int64_t group_size_{1};
    // Maximum number of entities kept per group. Values not larger than
    // group_size_ mean group_size_; use KeptGroupSize().
    int64_t max_group_size_{0};
    bool strict_group_size_{false};
    StrictGroupStrategy strict_group_strategy_{StrictGroupStrategy::PerGroup};
    int64_t strict_group_phase1_candidate_weight_{0};
    bool strict_group_skip_refine_{false};

    int64_t round_decimal_{0};
    FieldId field_id_;
    MetricType metric_type_;
    SearchParamsJson search_params_;
    BruteForceIndexParams brute_force_index_params_;
    std::vector<FieldId>
        group_by_field_ids_;  // Group by field IDs (single or multi-field)
    tracer::TraceContext trace_ctx_;
    bool materialized_view_involved = false;
    bool iterative_filter_execution = false;
    bool in_filter_execution = false;
    int32_t auto_in_filter_sample_rows = 0;
    InFilterProbeConfig in_filter_probe_cfg_{};
    std::optional<SearchIteratorV2Info> iterator_v2_info_ = std::nullopt;
    std::optional<std::string> json_path_;
    std::optional<milvus::DataType> json_type_;
    bool strict_cast_{false};
    std::shared_ptr<const IStructElementOffsets> struct_element_offsets_{
        nullptr};  // For element-level search
    bool global_refine_enable_{false};
    float search_topk_ratio_{0.0f};
    float refine_topk_ratio_{0.0f};
    // Number of rows visible to a growing-segment search, in logical row space.
    // Growing plans decide it ONCE from get_active_count(timestamp) and carry
    // it down so no kernel re-derives it. Sealed plans leave it unset: their
    // indexes are immutable and retain the empty-bitset fast path.
    //
    // Re-deriving it is not safe on a growing segment: a concurrent insert
    // publishes rows into the column storage (and into a nullable field's
    // offset mapping) before ack_responder_ advances, so a later read sees
    // rows this search must not touch. Reduce then validates offsets against
    // the acknowledged count and rejects them ("invalid offset ... rows num
    // ..."), or, if the ack catches up first, silently returns rows newer
    // than the query's MVCC timestamp.
    //
    // -1 means "not supplied" (sealed searches and direct callers). Growing
    // kernels fall back to computing it themselves for direct calls.
    int64_t active_count_{-1};

    bool
    element_level() const {
        return struct_element_offsets_ != nullptr;
    }

    bool
    has_group_by() const {
        return !group_by_field_ids_.empty();
    }

    int64_t
    KeptGroupSize() const {
        return std::max(group_size_, max_group_size_);
    }
};

}  // namespace milvus
