/* Copyright 2026 Stanford University
 * SPDX-License-Identifier: Apache-2.0
 */

#include "legion.h"
#include "legion/kernel/runtime.h"
#include "legion/nodes/index.h"
#include "legion/utilities/collectives.h"

using namespace Legion;

namespace {
  constexpr TaskID TOP_LEVEL_TASK_ID = 1;
  constexpr LegionColor NUM_COLORS = LEGION_MAX_BVH_FANOUT + 1;
  constexpr coord_t COLOR_WIDTH = 64;
  constexpr coord_t SPARSE_START = (NUM_COLORS - 1) * COLOR_WIDTH;

  void check(bool condition, const char* message)
  {
    if (!condition)
    {
      std::fprintf(stderr, "%s\n", message);
      std::abort();
    }
  }

  void report_progress(const Task* task, const char* message)
  {
    std::fprintf(
        stderr, "kdtree_nonmember shard %u %s\n", task->get_shard_id(),
        message);
  }

  void check_colors(
      Internal::IndexPartNode* partition, IndexSpace query,
      const std::vector<LegionColor>& expected)
  {
    std::vector<LegionColor> actual;
    check(
        partition->find_interfering_children_kd(
            Internal::runtime->get_node(query), actual),
        "Interference query did not use the kd-tree");
    check(actual == expected, "Unexpected interfering colors");
  }

  void top_level_task(
      const Task* task, const std::vector<PhysicalRegion>&, Context ctx,
      Runtime* runtime)
  {
    check(task->get_total_shards() == 4, "Expected four shards");
    report_progress(task, "creating cross-product partitions");

    const IndexSpaceT<1> parent = runtime->create_index_space(
        ctx, Rect<1>(0, NUM_COLORS * COLOR_WIDTH - 1));
    const IndexSpaceT<1> base_colors =
        runtime->create_index_space(ctx, Rect<1>(0, 1));
    const IndexSpaceT<1> source_colors =
        runtime->create_index_space(ctx, Rect<1>(0, NUM_COLORS - 1));
    const IndexPartitionT<1> base = runtime->create_pending_partition(
        ctx, parent, base_colors, LEGION_DISJOINT_INCOMPLETE_KIND);
    Transform<1, 1> transform;
    transform[0][0] = COLOR_WIDTH;
    const IndexPartition source = runtime->create_partition_by_restriction(
        ctx, parent, source_colors, transform, Rect<1>(0, COLOR_WIDTH - 1),
        LEGION_DISJOINT_COMPLETE_KIND);

    // Each source color intersects both base children. The final child of
    // the first cross-product partition is sparse, with gaps in its covering.
    std::vector<Rect<1>> warm_rects, cold_rects, sparse_gaps;
    std::vector<LegionColor> all_colors;
    for (LegionColor color = 0; color < NUM_COLORS; ++color)
    {
      const coord_t offset = color * COLOR_WIDTH;
      all_colors.push_back(color);
      cold_rects.emplace_back(
          offset + COLOR_WIDTH / 2, offset + COLOR_WIDTH - 1);
      if (color != NUM_COLORS - 1)
        warm_rects.emplace_back(offset, offset + COLOR_WIDTH / 2 - 1);
    }
    for (coord_t offset = 0; offset < COLOR_WIDTH / 2; offset += 2)
    {
      warm_rects.emplace_back(SPARSE_START + offset, SPARSE_START + offset);
      sparse_gaps.emplace_back(
          SPARSE_START + offset + 1, SPARSE_START + offset + 1);
    }
    const IndexSpaceT<1> warm_space =
        runtime->create_index_space(ctx, warm_rects);
    const IndexSpaceT<1> cold_space =
        runtime->create_index_space(ctx, cold_rects);
    const IndexSpaceT<1> warm_child = runtime->create_index_space_union(
        ctx, base, Point<1>(0), std::vector<IndexSpaceT<1>>{warm_space});
    const IndexSpaceT<1> cold_child = runtime->create_index_space_union(
        ctx, base, Point<1>(1), std::vector<IndexSpaceT<1>>{cold_space});
    std::map<IndexSpace, IndexPartition> partitions{
        {warm_child, IndexPartition::NO_PART},
        {cold_child, IndexPartition::NO_PART}};
    runtime->create_cross_product_partitions(
        ctx, base, source, partitions, LEGION_DISJOINT_COMPLETE_KIND);

    const IndexSpace dense = runtime->create_index_space(ctx, Rect<1>(0, 0));
    const IndexSpace sparse =
        runtime->create_index_space(ctx, Rect<1>(SPARSE_START, SPARSE_START));
    const IndexSpace gaps = runtime->create_index_space(ctx, sparse_gaps);
    PhaseBarrier warm_ready = runtime->create_phase_barrier(ctx, 4);

    Internal::IndexPartNode* warm =
        Internal::runtime->get_node(partitions.at(warm_child));
    Internal::IndexPartNode* cold =
        Internal::runtime->get_node(partitions.at(cold_child));
    check(
        warm->collective_mapping && warm->collective_mapping->size() == 2 &&
            cold->collective_mapping && cold->collective_mapping->size() == 2,
        "Expected two member address spaces per cross-product partition");
    const bool warm_member =
        warm->collective_mapping->contains(warm->local_space);
    const bool cold_member =
        cold->collective_mapping->contains(cold->local_space);
    check(warm_member != cold_member, "Expected one non-member copy per shard");

    // Only non-members query the cold partition, starting its gather.
    if (!cold_member)
    {
      report_progress(task, "querying the cold partition");
      check_colors(cold, parent, all_colors);
    }
    if (warm->is_owner())
    {
      report_progress(task, "building the warm partition tree");
      check_colors(warm, dense, {0});
    }
    report_progress(task, "waiting for the warm partition tree");
    warm_ready.arrive();
    // PhaseBarrier::wait waits on the previous generation.
    runtime->advance_phase_barrier(ctx, warm_ready).wait();

    // The first non-member request arrives after the owner built its tree.
    if (!warm_member)
    {
      report_progress(task, "querying the warm partition");
      check_colors(warm, dense, {0});
      check_colors(warm, sparse, {NUM_COLORS - 1});
      check_colors(warm, gaps, {});
      check_colors(warm, parent, all_colors);
    }

    report_progress(task, "destroying test resources");
    runtime->destroy_phase_barrier(ctx, warm_ready);
    runtime->destroy_index_space(ctx, gaps);
    runtime->destroy_index_space(ctx, sparse);
    runtime->destroy_index_space(ctx, dense);
    runtime->destroy_index_partition(ctx, partitions.at(cold_child));
    runtime->destroy_index_partition(ctx, partitions.at(warm_child));
    runtime->destroy_index_space(ctx, cold_space);
    runtime->destroy_index_space(ctx, warm_space);
    runtime->destroy_index_partition(ctx, source);
    runtime->destroy_index_partition(ctx, base);
    runtime->destroy_index_space(ctx, source_colors);
    runtime->destroy_index_space(ctx, base_colors);
    runtime->destroy_index_space(ctx, parent);
    report_progress(task, "finished the test task");
  }
}  // namespace

int main(int argc, char** argv)
{
  Runtime::set_top_level_task_id(TOP_LEVEL_TASK_ID);
  TaskVariantRegistrar registrar(TOP_LEVEL_TASK_ID, "kdtree_nonmember");
  registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
  registrar.set_replicable();
  Runtime::preregister_task_variant<top_level_task>(registrar);
  std::fputs("kdtree_nonmember starting the runtime\n", stderr);
  return Runtime::start(argc, argv);
}
