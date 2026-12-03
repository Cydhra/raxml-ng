#ifndef RAXML_NG_CHANGECONFIG_HPP
#define RAXML_NG_CHANGECONFIG_HPP

#include <utility>

#include "Heuristic.hpp"
#include "../../TreeInfo.hpp"
#include "../../loadbalance/PartitionAssignment.hpp"

class ChangeConfig : public InferenceHeuristic {
public:
    ChangeConfig(std::string batch_name,
                 std::unique_ptr<InferenceHeuristic> inner,
                 std::shared_ptr<SharedBatchResources> resources,
                 const unsigned num_trees,
                 const unsigned threads_per_worker,
                 std::shared_ptr<PartitionAssignmentList> part_assignments)
        : InferenceHeuristic(std::move(batch_name), std::move(inner), std::move(resources), num_trees,
                             threads_per_worker),
          part_assignments(std::move(part_assignments)) {
    }

    ChangeConfig(ChangeConfig &&other) noexcept = default;

    ChangeConfig &operator=(ChangeConfig &&other) noexcept = default;

    void do_optimize(std::optional<TreeInfo> &tree, unsigned int tree_id, const Options &opts, const TaskGroup &context,
                     SharedBatchResources &resources,
                     unsigned int worker_id, unsigned int thread_id) override;

protected:
    std::shared_ptr<PartitionAssignmentList> part_assignments;

    /**
     * Create and emplace the actual new TreeInfo object into the tree reference parameter.
     */
    virtual void emplace_topology(std::optional<TreeInfo> &tree, Tree &topology, unsigned int tree_id,
                                  const Options &opts,
                                  const TaskGroup &context, unsigned int worker_id,
                                  unsigned int thread_id, IDVector &new_tip_msa_map) = 0;
};

class ModelOverride : public ChangeConfig {
public:
    ModelOverride(const std::string &batch_name,
                  std::unique_ptr<InferenceHeuristic> inner,
                  const std::shared_ptr<SharedBatchResources> &resources,
                  const unsigned num_trees,
                  const unsigned threads_per_worker,
                  const std::shared_ptr<PartitionAssignmentList> &part_assignments,
                  const std::optional<std::string> &model_override)
        : ChangeConfig(batch_name, std::move(inner), resources, num_trees, threads_per_worker, part_assignments),
          model_override(model_override) {
    }

protected:
    /**
     * Model string for a model downgrade
     */
    std::optional<std::string> model_override;

    void emplace_topology(std::optional<TreeInfo> &tree, Tree &topology, unsigned tree_id, const Options &opts,
                          const TaskGroup &context, unsigned worker_id,
                          unsigned thread_id, IDVector &new_tip_msa_map) override;
};

class MaskSites : public ChangeConfig {
public:
    MaskSites(const std::string &batch_name,
              std::unique_ptr<InferenceHeuristic> inner,
              const std::shared_ptr<SharedBatchResources> &resources,
              const unsigned num_trees,
              const unsigned threads_per_worker,
              const std::shared_ptr<PartitionAssignmentList> &part_assignments,
              std::vector<uintVector> site_masks)
        : ChangeConfig(batch_name, std::move(inner), resources, num_trees, threads_per_worker, part_assignments),
          site_masks(std::move(site_masks)) {
    }

protected:
    /**
     * Site weights to multiply onto patterns as a mask. Set site weight to 0 to remove site from inference.
     */
    std::optional<std::vector<uintVector> > site_masks;

    void emplace_topology(std::optional<TreeInfo> &tree, Tree &topology, unsigned tree_id, const Options &opts,
                          const TaskGroup &context, unsigned worker_id,
                          unsigned thread_id, IDVector &new_tip_msa_map) override;
};

class ResetModel : public ChangeConfig {
public:
    ResetModel(const std::string &batch_name, std::unique_ptr<InferenceHeuristic> inner,
               const std::shared_ptr<SharedBatchResources> &resources, const unsigned num_trees, const unsigned threads_per_worker,
               const std::shared_ptr<PartitionAssignmentList> &part_assignments,
               std::shared_ptr<ModelMap> initial_model)
        : ChangeConfig(batch_name, std::move(inner), resources, num_trees, threads_per_worker, part_assignments),
          initial_model(std::move(initial_model)) {
    }

protected:
    std::shared_ptr<ModelMap> initial_model;

    void emplace_topology(std::optional<TreeInfo> &tree, Tree &topology, unsigned tree_id, const Options &opts,
                          const TaskGroup &context, unsigned worker_id,
                          unsigned thread_id, IDVector &new_tip_msa_map) override;
};

#endif //RAXML_NG_CHANGECONFIG_HPP
