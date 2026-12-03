#include "EbgGate.hpp"

#include "../../loadbalance/CoarseLoadBalancer.hpp"

static constexpr unsigned int BOOTSTRAP_SUPPORT_COUNT = 200;

void EbgGate::init_gate(const RaxmlInstance &instance, const ConstTreeRange &support_trees, const SmartBarrier &barrier, const unsigned int num_workers, const unsigned int worker_id) {
    if (!reference_support_tree) {
        barrier.enter();
        this->reset_gate(instance, support_trees, barrier, num_workers, worker_id);
    }
}

void EbgGate::reset_gate(const RaxmlInstance &instance, const ConstTreeRange &support_trees,
                         const SmartBarrier &barrier, const unsigned int
                         num_workers, const unsigned int worker_id) {
    if (bootstrap_support_trees.empty()) {
        barrier.enter();

        if (worker_id == 0) {
            bootstrap_support_trees.resize(BOOTSTRAP_SUPPORT_COUNT);
        }
        barrier.enter();

        CoarseAssignment bootstrap_tree_ids(BOOTSTRAP_SUPPORT_COUNT);
        std::iota(bootstrap_tree_ids.begin(), bootstrap_tree_ids.end(), 0);
        ContiguousCoarseLoadBalancer balancer{};
        const auto assignment = balancer.get_proc_assignments(bootstrap_tree_ids, num_workers, worker_id);

        for (const auto id: assignment) {
            bootstrap_support_trees.at(id) = generate_tree(instance, StartingTree::parsimony,
                                                           1234567 + static_cast<int>(id), true);
        }

        barrier.enter();
    }

    // the rest of the gate is decided by the thread leader alone
    if (worker_id == 0) {
        auto parsimony_trees = TreeList();
        parsimony_trees.reserve(support_trees.size());

        // we have to copy because EBG needs a list
        for (auto &tree: support_trees) {
            parsimony_trees.emplace_back(tree);
        }

        reference_support_tree = std::make_shared<CandidateEbgSupportTree>(baseline_tree, parsimony_trees, bootstrap_support_trees);
        reference_support_tree->compute();
        coraxlib_check_error("Could not calculate EBG tree support during gate initialization.");

        const auto split_count = reference_support_tree->num_splits();
        const auto *splits = reference_support_tree->reference_splits();
        const auto tip_count = static_cast<unsigned int>(baseline_tree.num_tips());
        ebg_support = reference_support_tree->support();

        ml_frequency.assign(split_count, 0.0);
        for (const auto &initial_ml_tree: *initial_ml_trees) {
            PllSplitSharedPtr initial_splits(
                corax_utree_split_create(&initial_ml_tree.pll_utree_root(),
                                         initial_ml_tree.num_tips(), nullptr),
                corax_utree_split_destroy);
            coraxlib_check_error("Could not create split during EbgGate initialization");

            for (std::size_t split_id = 0; split_id < split_count; ++split_id) {
                if (corax_utree_split_find(initial_splits.get(), splits[split_id], tip_count) >= 0)
                    ml_frequency[split_id] += 1.0;
            }
        }
        for (auto &frequency: ml_frequency)
            frequency /= static_cast<double>(initial_ml_trees->size());
    }

    barrier.enter();
}

TreeList EbgGate::gate_and_rank(TreeList candidates) const {
    TreeList selected;
    if (candidates.empty()) {
        return selected;
    }

    corax_reset_error();
    const auto split_count = reference_support_tree->num_splits();

    // count frequency of splits among candidate trees
    std::vector candidate_frequency(split_count, 0.0);
    for (const auto &candidate: candidates) {
        PllSplitSharedPtr candidate_splits(
            corax_utree_split_create(&candidate.pll_utree_root(),
                                     candidate.num_tips(),
                                     nullptr),
            corax_utree_split_destroy);
        coraxlib_check_error("Could not create split during EbgGate");

        for (std::size_t split_id = 0; split_id < split_count; ++split_id) {
            if (corax_utree_split_find(candidate_splits.get(),
                                       reference_support_tree->reference_splits()[split_id],
                                       baseline_tree.num_tips()) >= 0) {
                candidate_frequency[split_id] += 1.0;
            }
        }
    }

    for (auto &support: candidate_frequency) {
        support /= static_cast<double>(candidates.size());
    }

    // calculate error of EBG expectation and observed split frequency
    double ml_mae = 0.0;
    double candidate_mae = 0.0;
    double average_ml_support = 0.0;
    double average_candidate_support = 0.0;

    for (std::size_t split_id = 0; split_id < split_count; ++split_id) {
        average_ml_support += ml_frequency[split_id];
        average_candidate_support += candidate_frequency[split_id];
        ml_mae += std::abs(ml_frequency[split_id] - ebg_support[split_id]);
        candidate_mae += std::abs(candidate_frequency[split_id] - ebg_support[split_id]);
    }
    ml_mae /= static_cast<double>(split_count);
    candidate_mae /= static_cast<double>(split_count);
    average_ml_support /= static_cast<double>(split_count);
    average_candidate_support /= static_cast<double>(split_count);


    if (!std::isfinite(ml_mae) || !std::isfinite(candidate_mae) || candidate_mae - mae_margin >= ml_mae) {
        LOG_INFO_TS
                << "EBG-Gate failed: "
                << "ml_ebg_mae=" << ml_mae
                << ", candidate_ebg_mae=" << candidate_mae
                << ", average_ml_support=" << average_ml_support
                << ", average_candidate_support=" << average_candidate_support
                << std::endl;
        return selected;
        // ReSharper disable once CppRedundantElseKeywordInsideCompoundStatement
    } else {
        LOG_INFO_TS
                << "EBG-Gate passed: "
                << "ml_ebg_mae=" << ml_mae
                << ", candidate_ebg_mae=" << candidate_mae
                << ", average_ml_support=" << average_ml_support
                << ", average_candidate_support=" << average_candidate_support
                << std::endl;
    }

    // rank splits using the promise score of splits (i.e. splits with higher frequency are chosen preferentially)
    const auto promise_reference_count = std::min<std::size_t>(3, initial_ml_trees->size());
    std::vector<PllSplitSharedPtr> promise_splits;
    promise_splits.reserve(promise_reference_count);
    for (std::size_t reference_id = 0; reference_id < promise_reference_count; ++reference_id) {
        const auto &reference = initial_ml_trees->at(reference_id);
        PllSplitSharedPtr splits(
            corax_utree_split_create(&reference.pll_utree_root(),
                                     reference.num_tips(),
                                     nullptr),
            corax_utree_split_destroy);
        coraxlib_check_error("Could not create split during EbgGate");
        if (splits) {
            promise_splits.push_back(std::move(splits));
        }
    }

    std::deque<RankedCandidate> ranked_candidates;

    for (auto &candidate: candidates) {
        PllSplitSharedPtr candidate_splits(
            corax_utree_split_create(&candidate.pll_utree_root(),
                                     candidate.num_tips(),
                                     nullptr),
            corax_utree_split_destroy);
        if (!candidate_splits) {
            coraxlib_reset_error();
            return TreeList{};
        }

        unsigned int promise_score = 0;
        for (std::size_t split_id = 0; split_id < candidate.num_splits(); ++split_id) {
            const auto found = std::any_of(
                promise_splits.begin(),
                promise_splits.end(),
                [&](const PllSplitSharedPtr &reference) {
                    return corax_utree_split_find(
                               reference.get(),
                               candidate_splits.get()[split_id],
                               candidate.num_tips()) >= 0;
                });
            if (found) {
                ++promise_score;
            }
        }

        ranked_candidates.push_back({.tree = std::move(candidate), .promise_score = promise_score});
    }

    // sort candidates by promise of splits
    std::stable_sort(
        ranked_candidates.begin(),
        ranked_candidates.end(),
        [](const RankedCandidate &lhs, const RankedCandidate &rhs) {
            return lhs.promise_score > rhs.promise_score;
        });

    selected.reserve(ranked_candidates.size());
    for (auto &[tree, _]: ranked_candidates) {
        selected.push_back(std::move(tree));
    }

    return selected;
}
