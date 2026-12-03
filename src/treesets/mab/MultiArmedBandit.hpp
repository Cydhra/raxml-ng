#ifndef RAXML_MULTIARMEDBANDIT_HPP_
#define RAXML_MULTIARMEDBANDIT_HPP_

#include <shared_mutex>

#include "Bandit.hpp"

/**
 * A multi-armed bandit is an algorithm that selects between different heuristics and balances exploration (testing new
 * heuristics and measuring their success) and exploitation (getting as much success as possible).
 *
 * After each call to `select_next_bandit`, the method `take_measurement` should be called to report the reward the
 * bandit generated. Measurements can also be taken without advancing the MAB.
 */
template<class Heuristic>
class MultiArmedBandit {
public:
    explicit MultiArmedBandit() = default;

    MultiArmedBandit(const MultiArmedBandit &other) = delete;

    MultiArmedBandit(MultiArmedBandit &&other) noexcept = default;

    MultiArmedBandit &operator=(const MultiArmedBandit &other) = delete;

    MultiArmedBandit &operator=(MultiArmedBandit &&other) noexcept = default;

    /**
     * Add a single-arm bandit to this MAB instance.
     * It will be returned by the round-robin style selection as long it isn't assumed to be worse.
     *
     * @param bandit a bandit instance to add to this MAB
     *
     * @return the unique index of the bandit. This bandit can be identified and retrieved with this index as long as
     * this MAB instance exists.
     */
    size_t register_bandit(Bandit<Heuristic> &&bandit) {
        auto exclusive_lock = std::lock_guard(*selection_mutex);
        this->bandits.emplace_back(bandit);
        return this->bandits.size() - 1;
    }

    /**
     * Create a new single-arm bandit at the end of this MAB instance's bandit list.
     * It will be returned by the round-robin style selection as long it isn't assumed to be worse.
     *
     * @param name bandit's name
     * @param parameters the bandit's meta-parameters
     * @param maximum_success the maximum achievable success (required for greedy policy)
     *
     * @return the unique index of the bandit. This bandit can be identified and retrieved with this index as long as
     * this MAB instance exists.
     */
    size_t emplace_back(std::string name, Heuristic parameters, const double maximum_success) {
        auto exclusive_lock = std::lock_guard(*selection_mutex);
        this->bandits.emplace_back(name, parameters, maximum_success);
        return this->bandits.size() - 1;
    }

    /**
     * Get access to a previously registered bandit.
     *
     * @param index The index of the bandit in the MAB. Bandits are added in the order of their registration
     * @return A reference to the index-th bandit in the MAB
     */
    Bandit<Heuristic> &get_bandit(const unsigned int index) {
        return this->bandits.at(index);
    }

    /**
     * @return number of registered bandits (both, participating and non-participating)
     */
    [[nodiscard]] unsigned int num_bandits() const {
        return this->bandits.size();
    }

    /*+
     * @return number of iterations that were completed, i.e., a bandit was selected and a measurement returned.
     */
    [[nodiscard]] unsigned int num_iterations_completed() const {
        return this->iterations_completed;
    }

    /**
     * Select the next bandit according to the knowledge learned so far.
     * Bandits that are expected to be worse than the best known bandit are replaced with the best known bandit.
     *
     * @return A reference to the bandit that should be used according to the selection rule.
     */
    Bandit<Heuristic> &select_next_bandit() {
        std::shared_lock<std::shared_mutex> shared_lock(*this->selection_mutex);

        // shortcut if we forced the selection of only one bandit, to keep the logs clean
        if (this->bandits.size() == 1) {
            assert(this->bandits[0].participating); // if not, this MAB should be disabled
            return this->bandits[0];
        }

        // select next participating bandit
        size_t attempts = 0;
        do {
            this->bandit_cursor += 1;
            this->bandit_cursor %= this->bandits.size();

            if (++attempts > bandits.size()) {
                throw RaxmlException("No active bandit is participating in the MAB");
            }
        } while (!bandits[this->bandit_cursor].participating);

        auto &selected_bandit = this->bandits[this->bandit_cursor];
        auto &best_bandit = this->bandits[this->best_known_bandit];

        if (selected_bandit.num_samples() == 0) {
            RAXML_LOG_WORKER(LogLevel::info) << std::endl;
            LOG_WORKER_TS(LogLevel::info) << "Initial estimation of " << selected_bandit.get_name() << "."
                    << std::endl;
        } else {
            if (this->bandit_cursor != this->best_known_bandit && selected_bandit.is_worse_than(
                    best_bandit, iterations_completed)) {
                RAXML_LOG_WORKER(LogLevel::info) << std::endl;
                selected_bandit.explain_policy(LOG_WORKER_TS(LogLevel::info), best_bandit, iterations_completed);

                // check if the selected bandit is so bad that we can just delete it from the round-robin
                // because this requires both trees to have been selected thrice, this likely only ever excludes parsimony
                // TODO the exclusion mechanism should be encapsulated a bit better
                if (selected_bandit.is_hopeless(best_bandit, iterations_completed)) {
                    LOG_INFO_TS << "Excluding bandit " << selected_bandit.get_name() <<
                            " from algorithm because it is much worse than the others." << std::endl;
                    selected_bandit.participating = false;
                }

                return best_bandit;
            }

            if (this->bandit_cursor != this->best_known_bandit) {
                RAXML_LOG_WORKER(LogLevel::info) << std::endl;
                selected_bandit.explain_policy(LOG_WORKER_TS(LogLevel::info), best_bandit, iterations_completed);
            } else {
                RAXML_LOG_WORKER(LogLevel::info) << std::endl;
                LOG_WORKER_TS(LogLevel::info) << "Selecting bandit " << selected_bandit.get_name() <<
                        " (mean: " << best_bandit.get_throughput_mean() << ", upper confidence: " <<
                        best_bandit.get_upper_confidence(iterations_completed) << ")." << std::endl;
            }
        }

        return selected_bandit;
    }

    /**
     * Add a measurement to the given bandit and check if that bandit is now better than the current best bandit.
     *
     * @param current_bandit bandit which the measurement is for
     * @param batch the batch that created the measurement
     * @param iteration_completed whether the measurement was taken from a completed iteration. If false, the batch
     * will be modified with the measurement, but the MAB rule will not consider this as generating a reward for the
     * purposes of the selection rule. Calling take_measurement with this flag unset can be used to generated
     * measurements from prior knowledge or heuristics that are not part of the selection rule.
     */
    void take_measurement(Bandit<Heuristic> &current_bandit, const TunedBatch &batch, const bool iteration_completed) {
        auto exclusive_lock = std::lock_guard(*selection_mutex);

        current_bandit.take_measurement(batch, iterations_completed);

        // if the current bandit is not the best one, check if the best one has to be updated
        if (&current_bandit.get_parameters() != &this->bandits[best_known_bandit].get_parameters() && !std::isnan(
                this->bandits[best_known_bandit].get_normal_mean())) {
            if (current_bandit.get_upper_confidence(iterations_completed) > this->bandits[best_known_bandit].
                get_upper_confidence(iterations_completed)) {
                // find which index is the current bandit. We cannot rely on the cursor since that has been advanced by
                // concurrent batch groups
                auto cursor = std::find_if(this->bandits.begin(), this->bandits.end(),
                                           [&current_bandit](const Bandit<Heuristic> &element) {
                                               return element.get_parameters() == current_bandit.get_parameters();
                                           });
                if (cursor != this->bandits.end()) {
                    best_known_bandit = std::distance(this->bandits.begin(), cursor);
                } else {
                    LOG_WARN << "measured bandit is not in list" << std::endl;
                }
            }
        }

        // if this completes an iteration, update the counter for calculating confidence thresholds
        if (iteration_completed) {
            this->iterations_completed += 1;
        }
    }

    [[nodiscard]] bool has_bandit(std::string name) const {
        for (auto &bandit: this->bandits) {
            if (bandit.name == name) {
                return true;
            }
        }

        return false;
    }

    Bandit<Heuristic> &get_best_bandit() {
        return bandits[this->best_known_bandit];
    }

    /**
     * @return how many iterations have been completed (i.e., bandit was selected and has submitted the measurements).
     */
    [[nodiscard]] unsigned int get_iterations_completed() const {
        return iterations_completed;
    }

    /**
     * Disable the bandit with the given id. If no more bandit is available, return false to allow disabling the entire
     * MAB.
     * @param bandit_id id of the bandit given during registration
     * @return true, if the MAB has bandits remaining.
     */
    bool disable_bandit(size_t bandit_id) {
        auto exclusive_lock = std::lock_guard(*selection_mutex);

        this->bandits[bandit_id].participating = false;

        if (this->best_known_bandit == bandit_id) {
            // find new next best bandit
            auto new_best = std::max_element(this->bandits.begin(), this->bandits.end(),
                                             [](const Bandit<Heuristic> &a, const Bandit<Heuristic> &b) {
                                                 return !a.participating || (
                                                            b.participating && b.get_normal_mean() > a.
                                                            get_normal_mean());
                                             });

            auto index = std::distance(this->bandits.begin(), new_best);

            // if the new best one is not participating, no bandit is participating anymore
            if (!this->bandits[index].participating) {
                return false;
            }

            this->best_known_bandit = index;
        }

        return true;
    }

private:
    /**
     * Registered bandits in this MAB.
     * Bandits must not be removed from this list, because they can be uniquely identified by their index.
     * This list is implemented with a deque to avoid reallocations while batches hold references to the bandits
     * in the list.
     */
    std::deque<Bandit<Heuristic> > bandits = std::deque<Bandit<Heuristic> >();

    /**
     * Points to the bandit that was selected last.
     */
    unsigned int bandit_cursor = 0;

    /**
     * Points to the bandit that is assumed to be the best one (it has the highest mean, independent of the confidence
     * interval size)
     */
    unsigned int best_known_bandit = 0;

    /**
     * How many measurements were taken by this MAB.
     */
    unsigned int iterations_completed = 0;

    /**
     * Mutex guarding the bandit selection against concurrent modification of the MAB.
     * It also guards measurement against concurrent modification that would happen if two measurements arrived at once.
     */
    std::unique_ptr<std::shared_mutex> selection_mutex = std::make_unique<std::shared_mutex>();
};


#endif //RAXML_MULTIARMEDBANDIT_HPP_
