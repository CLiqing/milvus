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

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/FilterMapConfig.h"
#include "common/QueryInfo.h"
#include "common/Schema.h"
#include "common/Types.h"
#include "common/Vector.h"
#include "exec/QueryContext.h"
#include "exec/Task.h"
#include "expr/ITypeExpr.h"
#include "index/BitmapIndex.h"
#include "index/InvertedIndexTantivy.h"
#include "index/ScalarIndexSort.h"
#include "knowhere/comp/index_param.h"
#include "pb/plan.pb.h"
#include "plan/PlanNode.h"
#include "query/PlanImpl.h"
#include "segcore/SegmentGrowingImpl.h"
#include "segcore/SegmentSealed.h"
#include "segcore/Types.h"
#include "test_utils/DataGen.h"
#include "test_utils/cachinglayer_test_utils.h"
#include "test_utils/storage_test_utils.h"

namespace milvus::exec {
namespace {

using namespace milvus::segcore;

class ScopedFilterMapConfig {
 public:
    explicit ScopedFilterMapConfig(FilterMapConfig cfg)
        : prev_(GetDefaultFilterMapConfig()) {
        EXPECT_TRUE(SetDefaultFilterMapConfig(cfg));
    }

    ~ScopedFilterMapConfig() {
        SetDefaultFilterMapConfig(prev_);
    }

 private:
    FilterMapConfig prev_;
};

std::shared_ptr<expr::UnaryRangeFilterExpr>
MakeInt64LessThanExpr(FieldId fid, int64_t threshold) {
    expr::ColumnInfo col(fid, DataType::INT64);
    proto::plan::GenericValue val;
    val.set_int64_val(threshold);
    return std::make_shared<expr::UnaryRangeFilterExpr>(
        col, proto::plan::OpType::LessThan, val, std::vector<proto::plan::GenericValue>{});
}

std::shared_ptr<expr::TermFilterExpr>
MakeVarcharInExpr(FieldId fid, const std::vector<std::string>& terms) {
    expr::ColumnInfo col(fid, DataType::VARCHAR);
    std::vector<proto::plan::GenericValue> vals;
    vals.reserve(terms.size());
    for (const auto& s : terms) {
        proto::plan::GenericValue v;
        v.set_string_val(s);
        vals.push_back(std::move(v));
    }
    return std::make_shared<expr::TermFilterExpr>(col, vals);
}

ColumnVectorPtr
RunFilterAndMvcc(const SegmentInternalInterface* segment,
                 int64_t active_count,
                 const expr::TypedExprPtr& filter_expr,
                 Timestamp query_ts = MAX_TIMESTAMP,
                 Timestamp collection_ttl = 0) {
    auto filter_node =
        std::make_shared<plan::FilterBitsNode>("filter_1", filter_expr);
    auto mvcc_node = std::make_shared<plan::MvccNode>(
        "mvcc_1", std::vector<plan::PlanNodePtr>{filter_node});
    auto plan = plan::PlanFragment(mvcc_node);

    auto query_ctx = std::make_shared<QueryContext>(
        "test_sparse_pipeline",
        segment,
        active_count,
        query_ts,
        collection_ttl,
        0,
        query::PlanOptions{false},
        std::make_shared<QueryConfig>(
            std::unordered_map<std::string, std::string>{}));

    auto task = Task::Create("task_sparse_pipeline", plan, 0, query_ctx);
    RowVectorPtr last_output;
    while (auto out = task->Next()) {
        last_output = out;
    }
    if (!last_output) {
        return nullptr;
    }
    return std::dynamic_pointer_cast<ColumnVector>(last_output->child(0));
}

void
ExpectBitmapsEqual(const ColumnVectorPtr& sparse_col,
                   const ColumnVectorPtr& dense_col) {
    ASSERT_NE(sparse_col, nullptr);
    ASSERT_NE(dense_col, nullptr);
    ASSERT_EQ(sparse_col->size(), dense_col->size());
    const auto& lhs = sparse_col->GetBitmap();
    const auto& rhs = dense_col->GetBitmap();
    EXPECT_EQ(lhs.count(), rhs.count());
    for (int64_t i = 0; i < sparse_col->size(); ++i) {
        ASSERT_EQ(lhs[static_cast<size_t>(i)], rhs[static_cast<size_t>(i)])
            << "mismatch at row " << i;
    }
}

class SparseFilterPipelineTest : public ::testing::Test {
 protected:
    static constexpr int64_t kRows = 2000;
    static constexpr int64_t kDim = 16;
    // max_ratio = 0.005 on 2000 rows => exception_cap T = 10
    static constexpr double kMaxRatio = 0.005;
    static constexpr size_t kCap = 10;

    void
    SetUp() override {
        schema_ = std::make_shared<Schema>();
        vec_fid_ = schema_->AddDebugField(
            "vec", DataType::VECTOR_FLOAT, kDim, knowhere::metric::L2);
        pk_fid_ = schema_->AddDebugField("pk", DataType::INT64);
        raw_i64_fid_ = schema_->AddDebugField("raw_i64", DataType::INT64);
        sort_i64_fid_ = schema_->AddDebugField("sort_i64", DataType::INT64);
        bm_low_fid_ = schema_->AddDebugField("bm_low", DataType::INT64);
        bm_high_fid_ = schema_->AddDebugField("bm_high", DataType::INT64);
        inv_i64_fid_ = schema_->AddDebugField("inv_i64", DataType::INT64);
        raw_str_fid_ = schema_->AddDebugField("raw_str", DataType::VARCHAR);
        schema_->set_primary_field_id(pk_fid_);

        generated_ = std::make_unique<GeneratedData>(DataGen(schema_, kRows));

        // Populate deterministic column values:
        // - raw_i64[i] = i
        // - sort_i64[i] = (i * 73) % kRows (bijection, out-of-order row IDs!)
        // - bm_low[i] = (i < 50) ? i : 100 (cardinality 51 < 500 -> BITSET mode)
        // - bm_high[i] = i % 800 (cardinality 800 >= 500 -> ROARING mode)
        // - inv_i64[i] = i
        // - raw_str[i] = "row_" + std::to_string(i)
        raw_i64_.resize(kRows);
        sort_i64_.resize(kRows);
        bm_low_.resize(kRows);
        bm_high_.resize(kRows);
        inv_i64_.resize(kRows);
        raw_str_.resize(kRows);

        for (int64_t i = 0; i < kRows; ++i) {
            raw_i64_[i] = i;
            sort_i64_[i] = (i * 73) % kRows;
            bm_low_[i] = (i < 50) ? i : 100;
            bm_high_[i] = i;
            inv_i64_[i] = i;
            raw_str_[i] = "row_" + std::to_string(i);
        }

        for (auto& fd : *generated_->raw_->mutable_fields_data()) {
            const auto fid = fd.field_id();
            if (fid == pk_fid_.get() || fid == raw_i64_.size() * 0 + raw_i64_fid_.get()) {
                // handled below
            }
            if (fid == pk_fid_.get() || fid == raw_i64_fid_.get()) {
                auto* dst = fd.mutable_scalars()->mutable_long_data()->mutable_data();
                dst->Clear();
                for (auto v : raw_i64_) dst->Add(v);
            } else if (fid == sort_i64_fid_.get()) {
                auto* dst = fd.mutable_scalars()->mutable_long_data()->mutable_data();
                dst->Clear();
                for (auto v : sort_i64_) dst->Add(v);
            } else if (fid == bm_low_fid_.get()) {
                auto* dst = fd.mutable_scalars()->mutable_long_data()->mutable_data();
                dst->Clear();
                for (auto v : bm_low_) dst->Add(v);
            } else if (fid == bm_high_fid_.get()) {
                auto* dst = fd.mutable_scalars()->mutable_long_data()->mutable_data();
                dst->Clear();
                for (auto v : bm_high_) dst->Add(v);
            } else if (fid == inv_i64_fid_.get()) {
                auto* dst = fd.mutable_scalars()->mutable_long_data()->mutable_data();
                dst->Clear();
                for (auto v : inv_i64_) dst->Add(v);
            } else if (fid == raw_str_fid_.get()) {
                auto* dst = fd.mutable_scalars()->mutable_string_data()->mutable_data();
                dst->Clear();
                for (const auto& s : raw_str_) dst->Add(s);
            }
        }

        auto seg = CreateSealedWithFieldDataLoaded(schema_, *generated_);
        segment_ = SegmentSealedSPtr(seg.release());

        // 1. Load STL_SORT on sort_i64_fid_
        {
            auto sort_idx = index::CreateScalarIndexSort<int64_t>();
            sort_idx->Build(kRows, sort_i64_.data());
            LoadIndexInfo info{};
            info.field_id = sort_i64_fid_.get();
            info.field_type = DataType::INT64;
            info.index_params = GenIndexParams(sort_idx.get());
            info.cache_index =
                CreateTestCacheIndex("sparse_ut_sort", std::move(sort_idx));
            segment_->LoadIndex(info);
        }

        // 2. Load low-cardinality BITMAP (BITSET mode) on bm_low_fid_
        {
            auto bm_low_idx = std::make_unique<index::BitmapIndex<int64_t>>();
            bm_low_idx->Build(kRows, bm_low_.data());
            LoadIndexInfo info{};
            info.field_id = bm_low_fid_.get();
            info.field_type = DataType::INT64;
            info.index_params = GenIndexParams(bm_low_idx.get());
            info.cache_index = CreateTestCacheIndex("sparse_ut_bm_low",
                                                    std::move(bm_low_idx));
            segment_->LoadIndex(info);
        }

        // 3. Load high-cardinality BITMAP (ROARING mode) on bm_high_fid_
        {
            auto bm_high_idx = std::make_unique<index::BitmapIndex<int64_t>>();
            bm_high_idx->Build(kRows, bm_high_.data());
            LoadIndexInfo info{};
            info.field_id = bm_high_fid_.get();
            info.field_type = DataType::INT64;
            info.index_params = GenIndexParams(bm_high_idx.get());
            info.cache_index = CreateTestCacheIndex("sparse_ut_bm_high",
                                                    std::move(bm_high_idx));
            segment_->LoadIndex(info);
        }

        // 4. Load INVERTED index on inv_i64_fid_
        {
            auto inv_idx =
                std::make_unique<index::InvertedIndexTantivy<int64_t>>();
            Config cfg;
            inv_idx->BuildWithRawDataForUT(kRows, inv_i64_.data(), cfg);
            LoadIndexInfo info{};
            info.field_id = inv_i64_fid_.get();
            info.field_type = DataType::INT64;
            info.index_params = GenIndexParams(inv_idx.get());
            info.cache_index =
                CreateTestCacheIndex("sparse_ut_inv", std::move(inv_idx));
            segment_->LoadIndex(info);
        }
    }

    SchemaPtr schema_;
    FieldId vec_fid_;
    FieldId pk_fid_;
    FieldId raw_i64_fid_;
    FieldId sort_i64_fid_;
    FieldId bm_low_fid_;
    FieldId bm_high_fid_;
    FieldId inv_i64_fid_;
    FieldId raw_str_fid_;

    std::unique_ptr<GeneratedData> generated_;
    std::vector<int64_t> raw_i64_;
    std::vector<int64_t> sort_i64_;
    std::vector<int64_t> bm_low_;
    std::vector<int64_t> bm_high_;
    std::vector<int64_t> inv_i64_;
    std::vector<std::string> raw_str_;
    SegmentSealedSPtr segment_;
};

TEST_F(SparseFilterPipelineTest,
       IndexAgnosticSinglePredicatesStaySparseAtCapAndFallbackAtCapPlusOne) {
    struct Case {
        const char* name;
        expr::TypedExprPtr at_cap_expr;        // matches == kCap (10)
        expr::TypedExprPtr over_cap_expr;      // matches == kCap + 1 (11)
    };

    std::vector<std::string> str_at_cap;
    std::vector<std::string> str_over_cap;
    for (size_t i = 0; i < kCap; ++i) {
        str_at_cap.push_back("row_" + std::to_string(i));
        str_over_cap.push_back("row_" + std::to_string(i));
    }
    str_over_cap.push_back("row_" + std::to_string(kCap));

    std::vector<Case> cases = {
        {"RawNumeric",
         MakeInt64LessThanExpr(raw_i64_fid_, static_cast<int64_t>(kCap)),
         MakeInt64LessThanExpr(raw_i64_fid_, static_cast<int64_t>(kCap + 1))},
        {"RawVarchar",
         MakeVarcharInExpr(raw_str_fid_, str_at_cap),
         MakeVarcharInExpr(raw_str_fid_, str_over_cap)},
        {"StlSortIndex",
         MakeInt64LessThanExpr(sort_i64_fid_, static_cast<int64_t>(kCap)),
         MakeInt64LessThanExpr(sort_i64_fid_, static_cast<int64_t>(kCap + 1))},
        {"BitmapIndexBitsetMode",
         MakeInt64LessThanExpr(bm_low_fid_, static_cast<int64_t>(kCap)),
         MakeInt64LessThanExpr(bm_low_fid_, static_cast<int64_t>(kCap + 1))},
        {"BitmapIndexRoaringMode",
         MakeInt64LessThanExpr(bm_high_fid_, static_cast<int64_t>(kCap)),
         MakeInt64LessThanExpr(bm_high_fid_, static_cast<int64_t>(kCap + 1))},
        {"InvertedIndexTantivy",
         MakeInt64LessThanExpr(inv_i64_fid_, static_cast<int64_t>(kCap)),
         MakeInt64LessThanExpr(inv_i64_fid_, static_cast<int64_t>(kCap + 1))},
    };

    for (const auto& tc : cases) {
        SCOPED_TRACE(tc.name);

        ColumnVectorPtr baseline_at_cap;
        ColumnVectorPtr baseline_over_cap;
        {
            ScopedFilterMapConfig off({false, 1000, kMaxRatio});
            baseline_at_cap =
                RunFilterAndMvcc(segment_.get(), kRows, tc.at_cap_expr);
            baseline_over_cap =
                RunFilterAndMvcc(segment_.get(), kRows, tc.over_cap_expr);
            EXPECT_FALSE(baseline_at_cap->GetBitmap().is_sparse());
            EXPECT_FALSE(baseline_over_cap->GetBitmap().is_sparse());
        }

        {
            ScopedFilterMapConfig on({true, 1000, kMaxRatio});
            auto sparse_at_cap =
                RunFilterAndMvcc(segment_.get(), kRows, tc.at_cap_expr);
            ASSERT_NE(sparse_at_cap, nullptr);
            EXPECT_TRUE(sparse_at_cap->GetBitmap().is_enumerable_filtered())
                << tc.name << " should remain Sparse enumerable at V == T";
            EXPECT_EQ(kRows - sparse_at_cap->GetBitmap().count(), kCap);
            ExpectBitmapsEqual(sparse_at_cap, baseline_at_cap);

            auto promoted_over_cap =
                RunFilterAndMvcc(segment_.get(), kRows, tc.over_cap_expr);
            ASSERT_NE(promoted_over_cap, nullptr);
            EXPECT_FALSE(promoted_over_cap->GetBitmap().is_sparse())
                << tc.name << " should promote once to Dense at V == T + 1";
            EXPECT_EQ(kRows - promoted_over_cap->GetBitmap().count(), kCap + 1);
            ExpectBitmapsEqual(promoted_over_cap, baseline_over_cap);
        }
    }
}

TEST_F(SparseFilterPipelineTest, CompoundAndOrNotExpressionsStayOnDensePath) {
    auto lhs = MakeInt64LessThanExpr(sort_i64_fid_, 5);
    auto rhs = MakeInt64LessThanExpr(raw_i64_fid_, 5);

    auto and_expr = std::make_shared<expr::LogicalBinaryExpr>(
        expr::LogicalBinaryExpr::OpType::And, lhs, rhs);
    auto or_expr = std::make_shared<expr::LogicalBinaryExpr>(
        expr::LogicalBinaryExpr::OpType::Or, lhs, rhs);
    auto not_expr = std::make_shared<expr::LogicalUnaryExpr>(
        expr::LogicalUnaryExpr::OpType::LogicalNot,
        MakeInt64LessThanExpr(raw_i64_fid_, kRows - 3));

    for (const auto& compound :
         std::vector<expr::TypedExprPtr>{and_expr, or_expr, not_expr}) {
        ColumnVectorPtr baseline;
        {
            ScopedFilterMapConfig off({false, 1000, kMaxRatio});
            baseline = RunFilterAndMvcc(segment_.get(), kRows, compound);
        }
        {
            ScopedFilterMapConfig on({true, 1000, kMaxRatio});
            auto actual = RunFilterAndMvcc(segment_.get(), kRows, compound);
            ASSERT_NE(actual, nullptr);
            // Compound predicates must stay Dense upfront even when V <= T.
            EXPECT_FALSE(actual->GetBitmap().is_sparse());
            ExpectBitmapsEqual(actual, baseline);
        }
    }
}

TEST_F(SparseFilterPipelineTest, MvccDeletesPruneCandidatesWithoutDensifying) {
    // Delete PKs 0, 2, 4 at timestamp 10
    std::vector<idx_t> deleted_pks = {0, 2, 4};
    auto ids = std::make_unique<IdArray>();
    ids->mutable_int_id()->mutable_data()->Add(deleted_pks.begin(),
                                               deleted_pks.end());
    std::vector<Timestamp> del_ts(deleted_pks.size(), 10);
    LoadDeletedRecordInfo del_info{
        del_ts.data(), ids.get(), static_cast<int64_t>(deleted_pks.size())};
    segment_->LoadDeletedRecord(del_info);

    auto pred = MakeInt64LessThanExpr(inv_i64_fid_, 6);  // rows 0..5

    ColumnVectorPtr baseline;
    {
        ScopedFilterMapConfig off({false, 1000, kMaxRatio});
        baseline = RunFilterAndMvcc(segment_.get(), kRows, pred);
    }

    {
        ScopedFilterMapConfig on({true, 1000, kMaxRatio});
        auto sparse_out = RunFilterAndMvcc(segment_.get(), kRows, pred);
        ASSERT_NE(sparse_out, nullptr);
        EXPECT_TRUE(sparse_out->GetBitmap().is_enumerable_filtered());
        // 6 matched - 3 deleted = 3 surviving candidates ({1, 3, 5})
        EXPECT_EQ(kRows - sparse_out->GetBitmap().count(), 3u);
        ExpectBitmapsEqual(sparse_out, baseline);
    }
}

TEST_F(SparseFilterPipelineTest,
       VectorSearchWithIndexMatchesDenseBaselineForEnumerableAndPromoted) {
    // Attach an HNSW vector index (routed to Cardinal when INDEX_ENGINE=cardinal)
    const auto vec_col = generated_->get_col<float>(vec_fid_);
    auto vec_indexing = GenVecIndexing(
        kRows, kDim, vec_col.data(), knowhere::IndexEnum::INDEX_HNSW);
    LoadIndexInfo vec_load{};
    vec_load.field_id = vec_fid_.get();
    vec_load.field_type = DataType::VECTOR_FLOAT;
    vec_load.index_params = {
        {"index_type", knowhere::IndexEnum::INDEX_HNSW},
        {"metric_type", knowhere::metric::L2},
    };
    vec_load.cache_index =
        CreateTestCacheIndex("sparse_ut_vec_hnsw", std::move(vec_indexing));
    segment_->LoadIndex(vec_load);

    constexpr int64_t kNq = 3;
    constexpr int64_t kTopK = 5;
    query::PlaceholderGroup ph_group;
    query::Placeholder ph;
    ph.tag_ = "$0";
    ph.type_ = DataType::VECTOR_FLOAT;
    ph.num_of_queries_ = kNq;
    ph.line_sizeof_ = kDim * sizeof(float);
    ph.blob_.resize(kNq * kDim * sizeof(float));
    std::copy_n(vec_col.data(),
                kNq * kDim,
                reinterpret_cast<float*>(ph.blob_.data()));
    ph_group.emplace_back(std::move(ph));

    auto run_vector_search = [&](const expr::TypedExprPtr& pred) {
        auto filter_node =
            std::make_shared<plan::FilterBitsNode>("filter_vs", pred);
        auto mvcc_node = std::make_shared<plan::MvccNode>(
            "mvcc_vs", std::vector<plan::PlanNodePtr>{filter_node});
        auto search_node = std::make_shared<plan::VectorSearchNode>(
            "vs_1", std::vector<plan::PlanNodePtr>{mvcc_node});
        auto plan = plan::PlanFragment(search_node);

        auto query_ctx = std::make_shared<QueryContext>(
            "test_sparse_vs",
            segment_.get(),
            kRows,
            MAX_TIMESTAMP,
            0,
            0,
            query::PlanOptions{false},
            std::make_shared<QueryConfig>(
                std::unordered_map<std::string, std::string>{}));

        SearchInfo sinfo;
        sinfo.topk_ = kTopK;
        sinfo.metric_type_ = knowhere::metric::L2;
        sinfo.field_id_ = vec_fid_;
        sinfo.search_params_[knowhere::indexparam::EF] = 64;
        query_ctx->set_search_info(sinfo);
        query_ctx->set_placeholder_group(&ph_group);

        auto task = Task::Create("task_sparse_vs", plan, 0, query_ctx);
        while (auto out = task->Next()) {
            (void)out;
        }
        return query_ctx->get_search_result();
    };

    // Test V = 0 (empty short-circuit), V = 7 (<= T = 10, forced BF enumeration),
    // and V = 25 (> T = 10, Dense fallback)
    for (int64_t threshold : {int64_t(0), int64_t(7), int64_t(25)}) {
        SCOPED_TRACE(threshold);
        auto pred = MakeInt64LessThanExpr(sort_i64_fid_, threshold);

        SearchResult dense_res;
        {
            ScopedFilterMapConfig off({false, 1000, kMaxRatio});
            dense_res = run_vector_search(pred);
        }
        SearchResult sparse_res;
        {
            ScopedFilterMapConfig on({true, 1000, kMaxRatio});
            sparse_res = run_vector_search(pred);
        }

        ASSERT_EQ(sparse_res.seg_offsets_.size(),
                  dense_res.seg_offsets_.size());
        ASSERT_EQ(sparse_res.distances_.size(), dense_res.distances_.size());
        for (size_t i = 0; i < dense_res.seg_offsets_.size(); ++i) {
            EXPECT_EQ(sparse_res.seg_offsets_[i], dense_res.seg_offsets_[i])
                << "index " << i;
            if (dense_res.seg_offsets_[i] >= 0) {
                EXPECT_NEAR(
                    sparse_res.distances_[i], dense_res.distances_[i], 1e-4f)
                    << "index " << i;
            }
        }
    }
}

}  // namespace
}  // namespace milvus::exec
