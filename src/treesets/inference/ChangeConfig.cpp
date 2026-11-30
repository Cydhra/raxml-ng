#include "ChangeConfig.hpp"
#include "../batch/SharedBatchResources.hpp"

void ChangeConfig::do_optimize(std::optional<TreeInfo> &tree, const unsigned int tree_id, const Options &opts,
                               const TaskGroup &context, SharedBatchResources &, const unsigned int worker_id,
                               const unsigned int thread_id) {
    if (context.is_group_leader(worker_id, thread_id) && tree_id == 0) {
        LOG_INFO_TS << this->batch_name << ": Changing inference configuration..." << std::endl;
    }

    // generate new tip id map to ensure that no matter the order, the new topology has correctly assigned tips
    NameIdMap new_label_id_map;
    IDVector new_tip_msa_map;
    new_tip_msa_map.resize(resources->get_msa().taxon_count());
    size_t seq_id = 0;
    size_t free_tip_id = 0;
    for (const auto &tip_name: resources->get_msa().taxon_names()) {
        const auto tip_id = free_tip_id++;
        new_label_id_map[tip_name] = tip_id;
        new_tip_msa_map[tip_id] = seq_id++;
    }
    assert(free_tip_id == new_tip_msa_map.size());
    assert(new_label_id_map.size() == resources->get_msa().taxon_count());

    auto topology = tree->tree();
    topology.reset_tip_ids(new_label_id_map);

    if (this->model_override) {
        const auto model = Model(*this->model_override);
        tree.emplace(opts, topology, resources->get_msa(), new_tip_msa_map,
                     this->part_assignments->at(thread_id), &model);
    } else {
        if (site_masks) {
            tree.emplace(opts, topology, resources->get_msa(), new_tip_msa_map,
                         this->part_assignments->at(thread_id), *site_masks);
        } else {
            tree.emplace(opts, topology, resources->get_msa(), new_tip_msa_map,
                         this->part_assignments->at(thread_id));
        }
        assign_models(*tree, *this->initial_model);
    }
}
