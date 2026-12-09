#include "BatchQueue.hpp"

/**
 * The minimum rate at which a batch is finalized and no longer being reused.
 */
constexpr double MINIMUM_SUCCESS_RATE = 0.5;

/**
 * The minimum number of standard errors a p-value must be above the threshold to be considered certain.
 * This value was hand-tuned.
 */
constexpr double ERROR_THRESHOLD = 0.5;

/**
 * The maximum ratio between BP bias and BP standard deviation that the p-value may have to be considered certain.
 * This value was hand-tuned.
 */
constexpr double DEVIATION_THRESHOLD = 0.25;

static bool is_plausible(const double p_value, const double plausibility_threshold) {
    return p_value >= plausibility_threshold;
}

static bool is_certain(const double p_value, const double error, const double bias, const double test_dev,
                       const bool converged, const double plausibility_threshold) {
    return p_value - ERROR_THRESHOLD * error >= plausibility_threshold && bias / test_dev < DEVIATION_THRESHOLD && converged;
}

TunedBatch &BatchQueue::generate_batch(const unsigned int num_workers, const unsigned int num_threads,
                                       const std::lock_guard<std::mutex> &) {
    const std::string name_prefix = "Batch";

    const auto batch_name_index = this->batches.size();

    // place new batches at the end of the queue, it will be marked as unfinished and in-flight
    std::string batch_name = name_prefix + std::to_string(batch_name_index);
    this->batches.emplace_back(batch_name,
                               resources,
                               resources->get_msa(),
                               resources->get_reference_persite_loglh().size(),
                               this->batch_size,
                               num_threads,
                               num_workers,
                               load_balancer);

    const auto &batch = this->batches.back();

    // mark the batch as unfinished and reserved
    this->in_flight.emplace(batch.get_name());
    this->unfinished.emplace(batch.get_name());

    return this->batches[batch_name_index];
}

void BatchQueue::finalize_batch(TunedBatch &batch, const std::lock_guard<std::mutex> &) {
    LOG_WORKER_TS(LogLevel::info) << "Finalized " << batch.get_name() << " with " << batch.get_plausible_tree_count() <<
            " plausible trees." << std::endl;
    this->unfinished.erase(batch.get_name());

    for (unsigned int i = 0; i < batch.get_batch_size(); i++) {
        const auto p_value = batch.get_p_value(i);
        if (is_plausible(p_value, resources->get_plausibility_threshold())) {
            if (is_certain(p_value, batch.get_err_value(i), batch.get_bias_value(i), batch.get_test_dev_value(i),
                           batch.p_value_converged(i), resources->get_plausibility_threshold())) {
                finalized_plausible_trees.push_back(batch.get_tree(i));
            } else {
                finalized_uncertain_trees.push_back(UncertainTree_t{
                    batch.get_tree(i),
                    batch.get_per_site_lnl(i),
                });
            }
        }
    }

    batch.finalize();
}

TunedBatch &BatchQueue::select_next_batch(const MetaParameters &current_parameters, const unsigned int num_workers,
                                          const unsigned int num_threads) {
    TunedBatch *selected_batch = nullptr;

    // lock the batch mutex to avoid comodification of the list
    const std::lock_guard lock(batch_mutex);

    // check if there exists a batch that is compatible
    for (auto &batch: this->batches) {
        if (unfinished.find(batch.get_name()) != unfinished.end()) {
            if (in_flight.find(batch.get_name()) != in_flight.end()) {
                continue;
            }

            if (batch.is_compatible(current_parameters)) {
                selected_batch = &batch;
                batch.reuse_attempts = 0;
                break;
            }

            batch.reuse_attempts += 1;
            if (batch.reuse_attempts >= this->max_reuse_attempts) {
                this->finalize_batch(batch, lock);
            }
        }
    }

    if (!selected_batch) {
        selected_batch = &generate_batch(num_workers, num_threads, lock);
    } else {
        this->in_flight.emplace(selected_batch->get_name());
    }

    return *selected_batch;
}

std::optional<RetestBatch> BatchQueue::select_next_retest() {
    constexpr size_t RETEST_BATCH_SIZE = 16;
    const std::lock_guard lock(batch_mutex);

    if (this->finalized_uncertain_trees.size() < RETEST_BATCH_SIZE) {
        return std::nullopt;
    }

    std::vector<Tree> batch_trees;
    std::vector<std::vector<doubleVector> > batch_persite_lnl;
    batch_trees.reserve(RETEST_BATCH_SIZE);
    batch_persite_lnl.reserve(RETEST_BATCH_SIZE);

    for (size_t i = 0; i < RETEST_BATCH_SIZE; i++) {
        auto &[info, persite_lnl] = finalized_uncertain_trees.back();
        batch_trees.emplace_back(info);
        batch_persite_lnl.emplace_back(persite_lnl);
        finalized_uncertain_trees.pop_back();
    }

    return RetestBatch(resources, std::move(batch_trees), std::move(batch_persite_lnl));
}

static std::pair<unsigned int, unsigned int> recount_unfinished_trees(const std::deque<TunedBatch> &batches,
                                                                      std::unordered_set<std::string> unfinished,
                                                                      const double plausibility_threshold) {
    // this can be subject to race conditions, however we accept it, since it will at worst underestimate the amount of
    // plausible trees from unfinished batches.
    unsigned int unfinished_plausible = 0, unfinished_uncertain = 0;
    for (auto &batch_ref: batches) {
        if (unfinished.find(batch_ref.get_name()) != unfinished.cend()) {
            for (unsigned int i = 0; i < batch_ref.get_batch_size(); i++) {
                const auto p_value = batch_ref.get_p_value(i);
                if (is_plausible(p_value, plausibility_threshold)) {
                    if (is_certain(p_value, batch_ref.get_err_value(i), batch_ref.get_bias_value(i),
                                   batch_ref.get_test_dev_value(i), batch_ref.p_value_converged(i),
                                   plausibility_threshold)) {
                        unfinished_plausible += 1;
                    } else {
                        unfinished_uncertain += 1;
                    }
                }
            }
        }
    }

    return {unfinished_plausible, unfinished_uncertain};
}

void BatchQueue::finish_batch(TunedBatch &batch) {
    const std::lock_guard lock(batch_mutex);

    if (batch.get_plausible_tree_count() > static_cast<unsigned int>(
            static_cast<double>(this->batch_size) * MINIMUM_SUCCESS_RATE)) {
        this->finalize_batch(batch, lock);
    }

    auto [plausible, uncertain] = recount_unfinished_trees(this->batches, this->unfinished,
                                                           resources->get_plausibility_threshold());
    this->unfinished_plausible_trees = plausible;
    this->unfinished_uncertain_trees = uncertain;

    this->in_flight.erase(batch.get_name());
}

void BatchQueue::finish_retest(const RetestBatch &batch) {
    const std::lock_guard lock(batch_mutex);

    unsigned int plausible = 0;
    for (unsigned int i = 0; i < batch.get_batch_size(); i++) {
        const auto p_value = batch.get_p_value(i);
        // TODO replace with opts.significance_level
        if (is_plausible(p_value, resources->get_plausibility_threshold())) {
            finalized_plausible_trees.push_back(batch.get_tree(i));
            plausible += 1;
        }
    }
    LOG_INFO_TS << "Precision test found " << plausible << " plausible trees out of " << batch.get_batch_size() <<
            " uncertain candidates." << std::endl;
}

std::vector<Tree> const &BatchQueue::plausible_trees() {
    const std::lock_guard lock(batch_mutex);

    for (auto &batch: batches) {
        if (unfinished.find(batch.get_name()) != unfinished.end() && in_flight.find(batch.get_name()) == in_flight.
            end()) {
            if (in_flight.find(batch.get_name()) == in_flight.end()) {
                for (unsigned int i = 0; i < batch.get_batch_size(); i++) {
                    const auto p_value = batch.get_p_value(i);
                    if (is_plausible(p_value, resources->get_plausibility_threshold())) {
                        if (is_certain(p_value, batch.get_err_value(i), batch.get_bias_value(i),
                                       batch.get_test_dev_value(i), batch.p_value_converged(i),
                                       resources->get_plausibility_threshold())) {
                            this->finalized_plausible_trees.emplace_back(batch.get_tree(i));
                                       } else {
                                           this->finalized_uncertain_trees.emplace_back(UncertainTree_t{
                                               batch.get_tree(i),
                                               batch.get_per_site_lnl(i)
                                           });
                                       }
                    }
                }

                unfinished.erase(batch.get_name());
                batch.finalize();
            }
        }
    }

    return this->finalized_plausible_trees;
}
