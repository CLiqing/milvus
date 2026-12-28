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
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/Consts.h"
#include "common/FieldData.h"
#include "common/FilterMapConfig.h"
#include "common/QueryInfo.h"
#include "common/Schema.h"
#include "common/Tracer.h"
#include "common/Types.h"
#include "common/Vector.h"
#include "exec/QueryContext.h"
#include "exec/Task.h"
#include "exec/expression/ExprCache.h"
#include "expr/ITypeExpr.h"
#include "index/BitmapIndex.h"
#include "index/InvertedIndexTantivy.h"
#include "index/ScalarIndexSort.h"
#include "index/VectorMemIndex.h"
#include "knowhere/comp/index_param.h"
#include "knowhere/dataset.h"
#include "knowhere/version.h"
#include "pb/common.pb.h"
#include "pb/plan.pb.h"
#include "plan/PlanNode.h"
#include "query/PlanImpl.h"
#include "segcore/SegmentSealed.h"
#include "segcore/Types.h"
#include "storage/FileManager.h"
#include "storage/Util.h"
#include "test_utils/DataGen.h"
#include "test_utils/cachinglayer_test_utils.h"
#include "test_utils/storage_test_utils.h"

namespace milvus::exec {
namespace {

using namespace milvus::segcore;
using Clock = std::chrono::steady_clock;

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

class ScopedDisableExprCache {
 public:
    ScopedDisableExprCache() : prev_(ExprResCacheManager::IsEnabled()) {
        ExprResCacheManager::SetEnabled(false);
    }
    ~ScopedDisableExprCache() {
        ExprResCacheManager::SetEnabled(prev_);
    }

 private:
    bool prev_;
};

std::shared_ptr<expr::UnaryRangeFilterExpr>
MakeInt64LessThanExpr(FieldId fid, int64_t threshold) {
    expr::ColumnInfo col(fid, DataType::INT64);
    proto::plan::GenericValue val;
    val.set_int64_val(threshold);
    return std::make_shared<expr::UnaryRangeFilterExpr>(
        col,
        proto::plan::OpType::LessThan,
        val,
        std::vector<proto::plan::GenericValue>{});
}

struct Stats {
    double median_us = 0.0;
    double mean_us = 0.0;
    double p90_us = 0.0;
};

Stats
ComputeStats(std::vector<double> samples) {
    Stats s{};
    if (samples.empty()) {
        return s;
    }
    std::sort(samples.begin(), samples.end());
    s.median_us = samples[samples.size() / 2];
    s.p90_us = samples[static_cast<size_t>(samples.size() * 0.9)];
    double sum = std::accumulate(samples.begin(), samples.end(), 0.0);
    s.mean_us = sum / static_cast<double>(samples.size());
    return s;
}

ColumnVectorPtr
RunFilterAndMvccOnce(const SegmentInternalInterface* segment,
                     int64_t active_count,
                     const expr::TypedExprPtr& filter_expr) {
    auto filter_node =
        std::make_shared<plan::FilterBitsNode>("filter_1", filter_expr);
    auto mvcc_node = std::make_shared<plan::MvccNode>(
        "mvcc_1", std::vector<plan::PlanNodePtr>{filter_node});
    auto plan = plan::PlanFragment(mvcc_node);

    auto query_ctx = std::make_shared<QueryContext>(
        "bench_sparse_filter",
        segment,
        active_count,
        MAX_TIMESTAMP,
        0,
        0,
        query::PlanOptions{false},
        std::make_shared<QueryConfig>(
            std::unordered_map<std::string, std::string>{}));

    auto task = Task::Create("task_bench_filter", plan, 0, query_ctx);
    RowVectorPtr last_output;
    while (auto out = task->Next()) {
        last_output = out;
    }
    if (!last_output) {
        return nullptr;
    }
    return std::dynamic_pointer_cast<ColumnVector>(last_output->child(0));
}

bool
ReadFbinPrefix(const std::string& path,
               int64_t max_rows,
               int64_t& out_rows,
               int64_t& out_dim,
               std::vector<float>& out_data) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        return false;
    }
    uint32_t n = 0;
    uint32_t d = 0;
    in.read(reinterpret_cast<char*>(&n), sizeof(uint32_t));
    in.read(reinterpret_cast<char*>(&d), sizeof(uint32_t));
    if (!in.good() || n == 0 || d == 0) {
        return false;
    }
    out_rows = std::min<int64_t>(max_rows, static_cast<int64_t>(n));
    out_dim = static_cast<int64_t>(d);
    out_data.resize(static_cast<size_t>(out_rows * out_dim));
    in.read(reinterpret_cast<char*>(out_data.data()),
            static_cast<std::streamsize>(out_data.size() * sizeof(float)));
    return in.good();
}

void
AddInt64FieldBinlog(LoadFieldDataInfo& combined_load_info,
                    int64_t segment_id,
                    int64_t field_id,
                    const std::vector<int64_t>& values,
                    const storage::ChunkManagerPtr& cm) {
    auto fd = std::make_shared<milvus::FieldData<int64_t>>(DataType::INT64,
                                                           false);
    fd->FillFieldData(values.data(), values.size());
    std::vector<FieldDataPtr> chunks;
    chunks.push_back(std::move(fd));
    auto info = PrepareSingleFieldInsertBinlog(
        kCollectionID, kPartitionID, segment_id, field_id, std::move(chunks), cm);
    combined_load_info.field_infos.merge(info.field_infos);
}

void
AddFloatVecFieldBinlog(LoadFieldDataInfo& combined_load_info,
                       int64_t segment_id,
                       int64_t field_id,
                       int64_t dim,
                       int64_t rows,
                       const float* values,
                       const storage::ChunkManagerPtr& cm) {
    auto fd = std::make_shared<milvus::FieldData<milvus::FloatVector>>(
        dim, DataType::VECTOR_FLOAT, false);
    static_cast<milvus::FieldDataBase*>(fd.get())->FillFieldData(values, rows);
    std::vector<FieldDataPtr> chunks;
    chunks.push_back(std::move(fd));
    auto info = PrepareSingleFieldInsertBinlog(
        kCollectionID, kPartitionID, segment_id, field_id, std::move(chunks), cm);
    combined_load_info.field_infos.merge(info.field_infos);
}

TEST(SparseOverheadBench, MillionRowFilterBitInsertionAcrossProducers) {
    ScopedDisableExprCache no_cache;

    constexpr int64_t kRows = 1000000;
    constexpr int64_t kDummyDim = 4;
    constexpr int64_t kSegId = 9001;

    auto schema = std::make_shared<Schema>();
    auto vec_fid = schema->AddDebugField(
        "vec", DataType::VECTOR_FLOAT, kDummyDim, knowhere::metric::L2);
    auto pk_fid = schema->AddDebugField("pk", DataType::INT64);
    auto raw_fid = schema->AddDebugField("raw_perm", DataType::INT64);
    auto sort_fid = schema->AddDebugField("sort_perm", DataType::INT64);
    auto inv_fid = schema->AddDebugField("inv_bucket", DataType::INT64);
    auto bm_roar_fid = schema->AddDebugField("bm_roar", DataType::INT64);
    auto bm_bset_fid = schema->AddDebugField("bm_bset", DataType::INT64);
    schema->set_primary_field_id(pk_fid);

    std::cout << "\n[Setup] Preparing 1,000,000-row Sealed Segment + 4 Scalar Indexes..."
              << std::endl;

    std::vector<int64_t> row_ids(kRows);
    std::vector<int64_t> timestamps(kRows, 100);
    std::vector<int64_t> perm(kRows);
    for (int64_t i = 0; i < kRows; ++i) {
        row_ids[i] = i;
        perm[i] = i;
    }
    std::mt19937_64 rng(1732);
    std::shuffle(perm.begin(), perm.end(), rng);

    // inv_bucket: each value 0..9999 appears 100 times across random row IDs
    // bm_roar: each value 0..1999 appears 500 times (cardinality 2000 >= 500 -> Roaring)
    // bm_bset: each value 0..199 appears 5000 times (cardinality 200 < 500 -> Bitset)
    std::vector<int64_t> inv_bucket(kRows);
    std::vector<int64_t> bm_roar(kRows);
    std::vector<int64_t> bm_bset(kRows);
    for (int64_t i = 0; i < kRows; ++i) {
        inv_bucket[i] = perm[i] / 100;
        bm_roar[i] = perm[i] / 500;
        bm_bset[i] = perm[i] / 5000;
    }
    std::vector<float> dummy_vec(static_cast<size_t>(kRows * kDummyDim), 0.1f);

    auto cm = milvus::storage::RemoteChunkManagerSingleton::GetInstance()
                  .GetRemoteChunkManager();
    LoadFieldDataInfo load_info;
    AddInt64FieldBinlog(load_info, kSegId, RowFieldID.get(), row_ids, cm);
    AddInt64FieldBinlog(
        load_info, kSegId, TimestampFieldID.get(), timestamps, cm);
    AddInt64FieldBinlog(load_info, kSegId, pk_fid.get(), row_ids, cm);
    AddInt64FieldBinlog(load_info, kSegId, raw_fid.get(), perm, cm);
    AddInt64FieldBinlog(load_info, kSegId, sort_fid.get(), perm, cm);
    AddInt64FieldBinlog(load_info, kSegId, inv_fid.get(), inv_bucket, cm);
    AddInt64FieldBinlog(load_info, kSegId, bm_roar_fid.get(), bm_roar, cm);
    AddInt64FieldBinlog(load_info, kSegId, bm_bset_fid.get(), bm_bset, cm);
    AddFloatVecFieldBinlog(
        load_info, kSegId, vec_fid.get(), kDummyDim, kRows, dummy_vec.data(), cm);

    // Free temporary vectors not needed for index build
    dummy_vec.clear();
    dummy_vec.shrink_to_fit();

    auto seg_unique = CreateSealedSegment(schema, milvus::empty_index_meta, kSegId);
    SegmentSealedSPtr segment(seg_unique.release());
    auto load_status = LoadFieldData(segment.get(), &load_info);
    ASSERT_EQ(load_status.error_code, milvus::Success) << load_status.error_msg;

    // Build & attach STL_SORT, INVERTED, BITMAP(Roaring), BITMAP(Bitset)
    {
        auto sort_idx = index::CreateScalarIndexSort<int64_t>();
        sort_idx->Build(kRows, perm.data());
        LoadIndexInfo info{};
        info.field_id = sort_fid.get();
        info.field_type = DataType::INT64;
        info.index_params = GenIndexParams(sort_idx.get());
        info.cache_index =
            CreateTestCacheIndex("bench_1m_sort", std::move(sort_idx));
        segment->LoadIndex(info);
    }
    {
        auto inv_idx = std::make_unique<index::InvertedIndexTantivy<int64_t>>();
        Config cfg;
        inv_idx->BuildWithRawDataForUT(kRows, inv_bucket.data(), cfg);
        LoadIndexInfo info{};
        info.field_id = inv_fid.get();
        info.field_type = DataType::INT64;
        info.index_params = GenIndexParams(inv_idx.get());
        info.cache_index =
            CreateTestCacheIndex("bench_1m_inv", std::move(inv_idx));
        segment->LoadIndex(info);
    }
    {
        auto bm_r_idx = std::make_unique<index::BitmapIndex<int64_t>>();
        bm_r_idx->Build(kRows, bm_roar.data());
        LoadIndexInfo info{};
        info.field_id = bm_roar_fid.get();
        info.field_type = DataType::INT64;
        info.index_params = GenIndexParams(bm_r_idx.get());
        info.cache_index =
            CreateTestCacheIndex("bench_1m_bm_roar", std::move(bm_r_idx));
        segment->LoadIndex(info);
    }
    {
        auto bm_b_idx = std::make_unique<index::BitmapIndex<int64_t>>();
        bm_b_idx->Build(kRows, bm_bset.data());
        LoadIndexInfo info{};
        info.field_id = bm_bset_fid.get();
        info.field_type = DataType::INT64;
        info.index_params = GenIndexParams(bm_b_idx.get());
        info.cache_index =
            CreateTestCacheIndex("bench_1m_bm_bset", std::move(bm_b_idx));
        segment->LoadIndex(info);
    }

    struct ProducerSpec {
        const char* name;
        FieldId fid;
        int64_t bucket_size;  // threshold = target_hits / bucket_size
    };

    const std::vector<ProducerSpec> producers = {
        {"RawColumn(NoIdx)", raw_fid, 1},
        {"StlSortIndex", sort_fid, 1},
        {"InvertedTantivy", inv_fid, 100},
        {"BitmapRoaring", bm_roar_fid, 500},
        {"BitmapBitset", bm_bset_fid, 5000},
    };

    const std::vector<int64_t> target_hits_list = {
        500,     // 0.05% (Sparse)
        2000,    // 0.20% (Sparse)
        4000,    // 0.40% (Exact cap for maxRatio=0.004)
        4100,    // 0.41% (Just over cap=4000 -> worst-case cliff fallback!)
        4500,    // 0.45% (Cliff fallback for BitmapRoaring bucket=500)
        5000,    // 0.50% (Cliff fallback for BitmapBitset bucket=5000)
        10000,   // 1.00%
        20000,   // 2.00% (Exact cap for maxRatio=0.02)
        20500,   // 2.05% (Just over cap=20000 -> cliff fallback!)
        25000,   // 2.50%
        50000,   // 5.00% (Non-sparse)
        200000,  // 20.00% (Non-sparse)
        500000,  // 50.00% (Non-sparse)
    };

    for (double max_ratio : {0.004, 0.020}) {
        const size_t cap = static_cast<size_t>(kRows * max_ratio);
        std::cout << "\n========================================================================================\n"
                  << "[Suite 1] 1,000,000 Rows | FilterBitsNode + MvccNode Bit-Insertion Benchmark"
                  << " | minRows=50000, maxRatio=" << std::fixed
                  << std::setprecision(3) << max_ratio << " (cap=" << cap << ")\n"
                  << "========================================================================================\n"
                  << std::left << std::setw(18) << "Producer"
                  << std::right << std::setw(9) << "Hits"
                  << std::setw(9) << "HitRatio"
                  << std::setw(10) << "OnState"
                  << std::setw(12) << "Off_Med(us)"
                  << std::setw(12) << "On_Med(us)"
                  << std::setw(12) << "Delta(us)"
                  << std::setw(11) << "On/Off(%)" << "\n"
                  << "----------------------------------------------------------------------------------------\n";

        for (const auto& prod : producers) {
            for (int64_t hits : target_hits_list) {
                if (hits % prod.bucket_size != 0) {
                    continue;
                }
                const int64_t thresh = hits / prod.bucket_size;
                auto pred = MakeInt64LessThanExpr(prod.fid, thresh);

                // Warmup + correctness check
                bool on_is_enumerable = false;
                {
                    ScopedFilterMapConfig off({false, 50000, max_ratio});
                    auto off_out = RunFilterAndMvccOnce(segment.get(), kRows, pred);
                    ASSERT_NE(off_out, nullptr);
                    EXPECT_FALSE(off_out->GetBitmap().is_sparse());
                    EXPECT_EQ(kRows - static_cast<int64_t>(off_out->GetBitmap().count()),
                              hits);
                }
                {
                    ScopedFilterMapConfig on({true, 50000, max_ratio});
                    auto on_out = RunFilterAndMvccOnce(segment.get(), kRows, pred);
                    ASSERT_NE(on_out, nullptr);
                    on_is_enumerable = on_out->GetBitmap().is_enumerable_filtered();
                    const bool expect_enum = (static_cast<size_t>(hits) <= cap);
                    EXPECT_EQ(on_is_enumerable, expect_enum)
                        << prod.name << " hits=" << hits << " cap=" << cap;
                    EXPECT_EQ(kRows - static_cast<int64_t>(on_out->GetBitmap().count()),
                              hits);
                }

                constexpr int kWarmup = 3;
                constexpr int kIters = 21;
                for (int w = 0; w < kWarmup; ++w) {
                    {
                        ScopedFilterMapConfig off({false, 50000, max_ratio});
                        (void)RunFilterAndMvccOnce(segment.get(), kRows, pred);
                    }
                    {
                        ScopedFilterMapConfig on({true, 50000, max_ratio});
                        (void)RunFilterAndMvccOnce(segment.get(), kRows, pred);
                    }
                }

                std::vector<double> off_samples;
                std::vector<double> on_samples;
                off_samples.reserve(kIters);
                on_samples.reserve(kIters);

                for (int it = 0; it < kIters; ++it) {
                    {
                        ScopedFilterMapConfig off({false, 50000, max_ratio});
                        auto t0 = Clock::now();
                        auto res = RunFilterAndMvccOnce(segment.get(), kRows, pred);
                        auto t1 = Clock::now();
                        ASSERT_NE(res, nullptr);
                        off_samples.push_back(
                            std::chrono::duration<double, std::micro>(t1 - t0)
                                .count());
                    }
                    {
                        ScopedFilterMapConfig on({true, 50000, max_ratio});
                        auto t0 = Clock::now();
                        auto res = RunFilterAndMvccOnce(segment.get(), kRows, pred);
                        auto t1 = Clock::now();
                        ASSERT_NE(res, nullptr);
                        on_samples.push_back(
                            std::chrono::duration<double, std::micro>(t1 - t0)
                                .count());
                    }
                }

                const auto s_off = ComputeStats(std::move(off_samples));
                const auto s_on = ComputeStats(std::move(on_samples));
                const double delta = s_on.median_us - s_off.median_us;
                const double pct =
                    s_off.median_us > 0.0 ? (s_on.median_us / s_off.median_us * 100.0) : 100.0;

                std::cout << std::left << std::setw(18) << prod.name
                          << std::right << std::setw(9) << hits
                          << std::setw(8) << std::fixed << std::setprecision(2)
                          << (100.0 * static_cast<double>(hits) / kRows) << "%"
                          << std::setw(10) << (on_is_enumerable ? "SPARSE" : "DENSE_FB")
                          << std::setw(12) << std::setprecision(1) << s_off.median_us
                          << std::setw(12) << std::setprecision(1) << s_on.median_us
                          << std::setw(12) << std::showpos << std::setprecision(1) << delta
                          << std::noshowpos
                          << std::setw(10) << std::setprecision(1) << pct << "%\n";
            }
            std::cout << "----------------------------------------------------------------------------------------\n";
        }
    }
}

TEST(SparseOverheadBench, RealCohere768dEndToEndFilterAndCardinalSearch) {
    ScopedDisableExprCache no_cache;

    const char* env_cohere = std::getenv("COHERE_DATA_DIR");
    const std::string cohere_dir =
        env_cohere != nullptr ? env_cohere : "/mnt/cardinal-nvme/cardinal_tests_data/cohere1m";
    const std::string base_path = cohere_dir + "/base_norm.fbin";
    const std::string query_path = cohere_dir + "/query_norm.fbin";

    constexpr int64_t kTargetRows = 100000;
    int64_t kRows = 0;
    int64_t kDim = 0;
    std::vector<float> base_vecs;
    ASSERT_TRUE(ReadFbinPrefix(base_path, kTargetRows, kRows, kDim, base_vecs))
        << "Failed to read " << base_path;
    ASSERT_EQ(kRows, kTargetRows);
    ASSERT_EQ(kDim, 768);

    int64_t q_rows = 0;
    int64_t q_dim = 0;
    std::vector<float> query_vecs;
    ASSERT_TRUE(ReadFbinPrefix(query_path, 50, q_rows, q_dim, query_vecs))
        << "Failed to read " << query_path;
    ASSERT_EQ(q_dim, kDim);

    constexpr int64_t kSegId = 9002;
    auto schema = std::make_shared<Schema>();
    auto vec_fid = schema->AddDebugField(
        "vec", DataType::VECTOR_FLOAT, kDim, knowhere::metric::IP);
    auto pk_fid = schema->AddDebugField("pk", DataType::INT64);
    auto raw_fid = schema->AddDebugField("raw_perm", DataType::INT64);
    auto sort_fid = schema->AddDebugField("sort_perm", DataType::INT64);
    auto inv_fid = schema->AddDebugField("inv_bucket", DataType::INT64);
    schema->set_primary_field_id(pk_fid);

    std::cout << "\n[Setup] Preparing 100,000-row Real Cohere 768d Segment + Cardinal v2 HNSW (M=16, efC=100)..."
              << std::endl;

    std::vector<int64_t> row_ids(kRows);
    std::vector<int64_t> timestamps(kRows, 100);
    std::vector<int64_t> perm(kRows);
    for (int64_t i = 0; i < kRows; ++i) {
        row_ids[i] = i;
        perm[i] = i;
    }
    std::mt19937_64 rng(1732);
    std::shuffle(perm.begin(), perm.end(), rng);

    std::vector<int64_t> inv_bucket(kRows);
    for (int64_t i = 0; i < kRows; ++i) {
        inv_bucket[i] = perm[i] / 50;  // 2000 terms, 50 docs each
    }

    auto cm = milvus::storage::RemoteChunkManagerSingleton::GetInstance()
                  .GetRemoteChunkManager();
    LoadFieldDataInfo load_info;
    AddInt64FieldBinlog(load_info, kSegId, RowFieldID.get(), row_ids, cm);
    AddInt64FieldBinlog(
        load_info, kSegId, TimestampFieldID.get(), timestamps, cm);
    AddInt64FieldBinlog(load_info, kSegId, pk_fid.get(), row_ids, cm);
    AddInt64FieldBinlog(load_info, kSegId, raw_fid.get(), perm, cm);
    AddInt64FieldBinlog(load_info, kSegId, sort_fid.get(), perm, cm);
    AddInt64FieldBinlog(load_info, kSegId, inv_fid.get(), inv_bucket, cm);

    auto seg_unique = CreateSealedSegment(schema, milvus::empty_index_meta, kSegId);
    SegmentSealedSPtr segment(seg_unique.release());
    auto load_status = LoadFieldData(segment.get(), &load_info);
    ASSERT_EQ(load_status.error_code, milvus::Success) << load_status.error_msg;

    // Scalar indexes
    {
        auto sort_idx = index::CreateScalarIndexSort<int64_t>();
        sort_idx->Build(kRows, perm.data());
        LoadIndexInfo info{};
        info.field_id = sort_fid.get();
        info.field_type = DataType::INT64;
        info.index_params = GenIndexParams(sort_idx.get());
        info.cache_index =
            CreateTestCacheIndex("bench_cohere_sort", std::move(sort_idx));
        segment->LoadIndex(info);
    }
    {
        auto inv_idx = std::make_unique<index::InvertedIndexTantivy<int64_t>>();
        Config cfg;
        inv_idx->BuildWithRawDataForUT(kRows, inv_bucket.data(), cfg);
        LoadIndexInfo info{};
        info.field_id = inv_fid.get();
        info.field_type = DataType::INT64;
        info.index_params = GenIndexParams(inv_idx.get());
        info.cache_index =
            CreateTestCacheIndex("bench_cohere_inv", std::move(inv_idx));
        segment->LoadIndex(info);
    }

    // Build Cardinal v2 HNSW index on 100K x 768d Cohere vectors
    {
        const int32_t max_ver =
            knowhere::Version::GetMaximumVersion().VersionNumber();
        auto conf = knowhere::Json{
            {knowhere::meta::METRIC_TYPE, knowhere::metric::IP},
            {knowhere::meta::DIM, std::to_string(kDim)},
            {knowhere::indexparam::HNSW_M, 16},
            {knowhere::indexparam::EFCONSTRUCTION, 100},
            {knowhere::meta::DEVICE_ID, 0},
        };
        auto database = knowhere::GenDataSet(kRows, kDim, base_vecs.data());
        milvus::storage::FieldDataMeta field_data_meta{1, 2, kSegId, vec_fid.get()};
        milvus::storage::IndexMeta index_meta{kSegId, vec_fid.get(), 5000, 1};
        milvus::storage::StorageConfig storage_config;
        storage_config.storage_type = "local";
        storage_config.root_path = TestRemotePath;
        auto chunk_manager = milvus::storage::CreateChunkManager(storage_config);
        auto fs = milvus::storage::InitArrowFileSystem(storage_config);
        milvus::storage::FileManagerContext file_manager_context(
            field_data_meta, index_meta, chunk_manager, fs);
        auto vec_indexing = std::make_unique<index::VectorMemIndex<float>>(
            DataType::NONE,
            knowhere::IndexEnum::INDEX_HNSW,
            knowhere::metric::IP,
            max_ver,
            /*use_knowhere_build_pool=*/true,
            file_manager_context);
        vec_indexing->BuildWithDataset(database, conf);
        auto create_index_result = vec_indexing->Upload();
        conf["index_files"] = create_index_result->GetIndexFiles();
        conf[milvus::LOAD_PRIORITY] = milvus::proto::common::LoadPriority::HIGH;
        vec_indexing->Load(milvus::tracer::TraceContext{}, conf);

        // Free raw vector buffer after index Load
        base_vecs.clear();
        base_vecs.shrink_to_fit();

        LoadIndexInfo vec_load{};
        vec_load.field_id = vec_fid.get();
        vec_load.field_type = DataType::VECTOR_FLOAT;
        vec_load.index_params = {
            {"index_type", knowhere::IndexEnum::INDEX_HNSW},
            {"metric_type", knowhere::metric::IP},
        };
        vec_load.cache_index = CreateTestCacheIndex(
            "bench_cohere_cardinal_hnsw", std::move(vec_indexing));
        segment->LoadIndex(vec_load);
    }

    constexpr int64_t kNq = 1;
    constexpr int64_t kTopK = 10;
    constexpr int kNumQueries = 20;

    std::vector<query::PlaceholderGroup> ph_groups(kNumQueries);
    for (int q = 0; q < kNumQueries; ++q) {
        query::Placeholder ph;
        ph.tag_ = "$0";
        ph.num_of_queries_ = kNq;
        ph.blob_.resize(static_cast<size_t>(kNq * kDim * sizeof(float)));
        std::copy_n(query_vecs.data() + q * kDim,
                    kNq * kDim,
                    reinterpret_cast<float*>(ph.blob_.data()));
        ph_groups[q].emplace_back(std::move(ph));
    }

    auto run_e2e_search = [&](const expr::TypedExprPtr& pred, int q_idx) {
        auto filter_node =
            std::make_shared<plan::FilterBitsNode>("filter_vs", pred);
        auto mvcc_node = std::make_shared<plan::MvccNode>(
            "mvcc_vs", std::vector<plan::PlanNodePtr>{filter_node});
        auto search_node = std::make_shared<plan::VectorSearchNode>(
            "vs_1", std::vector<plan::PlanNodePtr>{mvcc_node});
        auto plan = plan::PlanFragment(search_node);

        auto query_ctx = std::make_shared<QueryContext>(
            "bench_cohere_vs",
            segment.get(),
            kRows,
            MAX_TIMESTAMP,
            0,
            0,
            query::PlanOptions{false},
            std::make_shared<QueryConfig>(
                std::unordered_map<std::string, std::string>{}));

        SearchInfo sinfo;
        sinfo.topk_ = kTopK;
        sinfo.metric_type_ = knowhere::metric::IP;
        sinfo.field_id_ = vec_fid;
        sinfo.search_params_[knowhere::indexparam::EF] = 64;
        query_ctx->set_search_info(sinfo);
        query_ctx->set_placeholder_group(&ph_groups[q_idx]);

        auto task = Task::Create("task_cohere_vs", plan, 0, query_ctx);
        while (auto out = task->Next()) {
            (void)out;
        }
        return query_ctx->get_search_result();
    };

    struct ProducerSpec {
        const char* name;
        FieldId fid;
        int64_t bucket_size;
    };
    const std::vector<ProducerSpec> producers = {
        {"InvertedTantivy", inv_fid, 50},
        {"StlSortIndex", sort_fid, 1},
        {"RawColumn(NoIdx)", raw_fid, 1},
    };

    const std::vector<int64_t> hits_list = {
        100,    // 0.10% (Sparse)
        400,    // 0.40% (Exact cap for maxRatio=0.004)
        450,    // 0.45% (Just over cap=400 -> cliff fallback!)
        1000,   // 1.00%
        2000,   // 2.00% (Exact cap for maxRatio=0.02)
        2050,   // 2.05% (Just over cap=2000 -> cliff fallback!)
        5000,   // 5.00% (Non-sparse)
        20000,  // 20.00% (Non-sparse)
        50000,  // 50.00% (Non-sparse)
    };

    for (double max_ratio : {0.004, 0.020}) {
        const size_t cap = static_cast<size_t>(kRows * max_ratio);
        std::cout << "\n========================================================================================================\n"
                  << "[Suite 2] Real Cohere 100K x 768d | End-to-End (Filter+MVCC+Cardinal HNSW Search, NQ=1, topK=10, ef=64)\n"
                  << "          minRows=50000, maxRatio=" << std::fixed
                  << std::setprecision(3) << max_ratio << " (cap=" << cap << ")\n"
                  << "========================================================================================================\n"
                  << std::left << std::setw(18) << "Producer"
                  << std::right << std::setw(8) << "Hits"
                  << std::setw(8) << "Ratio"
                  << std::setw(10) << "OnState"
                  << std::setw(13) << "Filt_Off(us)"
                  << std::setw(13) << "Filt_On(us)"
                  << std::setw(13) << "E2E_Off(us)"
                  << std::setw(13) << "E2E_On(us)"
                  << std::setw(11) << "E2E_On/Off" << "\n"
                  << "--------------------------------------------------------------------------------------------------------\n";

        for (const auto& prod : producers) {
            for (int64_t hits : hits_list) {
                if (hits % prod.bucket_size != 0) {
                    continue;
                }
                const int64_t thresh = hits / prod.bucket_size;
                auto pred = MakeInt64LessThanExpr(prod.fid, thresh);

                bool on_is_enum = false;
                {
                    ScopedFilterMapConfig on({true, 50000, max_ratio});
                    auto out = RunFilterAndMvccOnce(segment.get(), kRows, pred);
                    ASSERT_NE(out, nullptr);
                    on_is_enum = out->GetBitmap().is_enumerable_filtered();
                }

                // Warmup
                for (int w = 0; w < 3; ++w) {
                    {
                        ScopedFilterMapConfig off({false, 50000, max_ratio});
                        (void)run_e2e_search(pred, w % kNumQueries);
                    }
                    {
                        ScopedFilterMapConfig on({true, 50000, max_ratio});
                        (void)run_e2e_search(pred, w % kNumQueries);
                    }
                }

                std::vector<double> f_off, f_on, e2e_off, e2e_on;
                for (int q = 0; q < kNumQueries; ++q) {
                    {
                        ScopedFilterMapConfig off({false, 50000, max_ratio});
                        auto tf0 = Clock::now();
                        auto fb = RunFilterAndMvccOnce(segment.get(), kRows, pred);
                        auto tf1 = Clock::now();
                        ASSERT_NE(fb, nullptr);
                        f_off.push_back(
                            std::chrono::duration<double, std::micro>(tf1 - tf0)
                                .count());

                        auto t0 = Clock::now();
                        auto sr = run_e2e_search(pred, q);
                        auto t1 = Clock::now();
                        ASSERT_EQ(sr.seg_offsets_.size(), static_cast<size_t>(kTopK));
                        e2e_off.push_back(
                            std::chrono::duration<double, std::micro>(t1 - t0)
                                .count());
                    }
                    {
                        ScopedFilterMapConfig on({true, 50000, max_ratio});
                        auto tf0 = Clock::now();
                        auto fb = RunFilterAndMvccOnce(segment.get(), kRows, pred);
                        auto tf1 = Clock::now();
                        ASSERT_NE(fb, nullptr);
                        f_on.push_back(
                            std::chrono::duration<double, std::micro>(tf1 - tf0)
                                .count());

                        auto t0 = Clock::now();
                        auto sr = run_e2e_search(pred, q);
                        auto t1 = Clock::now();
                        ASSERT_EQ(sr.seg_offsets_.size(), static_cast<size_t>(kTopK));
                        e2e_on.push_back(
                            std::chrono::duration<double, std::micro>(t1 - t0)
                                .count());
                    }
                }

                const auto sf_off = ComputeStats(std::move(f_off));
                const auto sf_on = ComputeStats(std::move(f_on));
                const auto se_off = ComputeStats(std::move(e2e_off));
                const auto se_on = ComputeStats(std::move(e2e_on));
                const double e2e_pct =
                    se_off.median_us > 0.0
                        ? (se_on.median_us / se_off.median_us * 100.0)
                        : 100.0;

                std::cout << std::left << std::setw(18) << prod.name
                          << std::right << std::setw(8) << hits
                          << std::setw(7) << std::fixed << std::setprecision(2)
                          << (100.0 * static_cast<double>(hits) / kRows) << "%"
                          << std::setw(10) << (on_is_enum ? "SPARSE" : "DENSE_FB")
                          << std::setw(13) << std::setprecision(1) << sf_off.median_us
                          << std::setw(13) << std::setprecision(1) << sf_on.median_us
                          << std::setw(13) << std::setprecision(1) << se_off.median_us
                          << std::setw(13) << std::setprecision(1) << se_on.median_us
                          << std::setw(10) << std::setprecision(1) << e2e_pct << "%\n";
            }
            std::cout << "--------------------------------------------------------------------------------------------------------\n";
        }
    }
}

}  // namespace
}  // namespace milvus::exec
