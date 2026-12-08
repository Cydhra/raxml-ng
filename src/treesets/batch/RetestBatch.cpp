#include "RetestBatch.hpp"

void RetestBatch::run_test(const TaskGroup &context, const unsigned int worker_id, const unsigned int thread_id) {
    LOG_INFO_TS << "Repeating AU test for " << trees.size() << " uncertain trees." << std::endl;
    auto &au_test = resources->get_precision_au_test(context);

    if (context.is_group_leader(worker_id, thread_id)) {
        au_test.replace_test_vectors(reference_tree_count, this->persite_lnl);
    }
    context.enter_barrier();

    au_test.run_test(context.get_group_thread_id(worker_id, thread_id));

    // no barrier needed here because the leader calculates the p-values and then is the only one using them here
    if (context.is_group_leader(worker_id, thread_id)) {
        auto au_p_values = au_test.get_p_values();
        auto p_values_iter = au_p_values.begin() + reference_tree_count;
        auto au_err_values = au_test.get_error_values();
        auto err_values_iter = au_err_values.begin() + reference_tree_count;
        auto plausible = 0;

        for (unsigned int i = 0; i < trees.size(); i++) {
            p_values[i] = *p_values_iter++;
            error_values[i] = *err_values_iter++;
            plausible += 1;
        }

        LOG_INFO_TS << "Precision test found " << plausible << " plausible trees out of " << trees.size() << " uncertain candidates." << std::endl;
    }
}

double RetestBatch::get_p_value(const unsigned int tree_index) const {
    return this->p_values[tree_index];
}

double RetestBatch::get_err_value(const unsigned int tree_index) const {
    return this->error_values[tree_index];
}

const Tree &RetestBatch::get_tree(const unsigned int tree_index) const {
    return this->trees[tree_index];
}
