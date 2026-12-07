#ifndef RAXML_AUTEST_HPP_
#define RAXML_AUTEST_HPP_

#include <memory>
#include <utility>
#include "../types.hpp"
#include "../PartitionedMSA.hpp"
#include "../loadbalance/CoarseLoadBalancer.hpp"
#include "../pool/SmartBarrier.hpp"

extern const doubleVector AU_DEFAULT_SCALES;
extern const uintVector AU_DEFAULT_REPS;
extern const unsigned int AU_DEFAULT_RUNS;
extern const double AU_DEFAULT_CUTOFF;

/**
 * Calculates RELL bootstrap replicates at different replicate sequence lengths in parallel, calculate empirical CDF
 * functions from the resulting BP counts, and calculate the AU test p-value from that.
 *
 * The class is instanced with a pointer to the MSA and persite-loglikelihood matrix, as well as scaling factors for the
 * replicate sequence lengths and number of replicates per scale, a random seed, and the number of trees.
 *
 * It then allows repeated calculation of the AU test in parallel, as long as the number of trees remains constant.
 * The bootstrapping and p value calculation happens in three steps, since some of them can be run in parallel, and
 * some happen on one thread only, after gathering the data.
 */
class AuTest {
public:
    /** AU test with default scales and a common number of replicates per scale. */
    AuTest(const std::shared_ptr<PartitionedMSA> &msa,
           std::vector<std::vector<const double *> > persite_loglh,
           const unsigned int num_reps_per_run,
           const unsigned int seed) : AuTest(msa, std::move(persite_loglh),
                                             AU_DEFAULT_SCALES, uintVector(AU_DEFAULT_RUNS, num_reps_per_run), seed) {
    }

    AuTest(std::shared_ptr<PartitionedMSA> msa,
           std::vector<std::vector<const double *> > loglh_matrices,
           doubleVector scales,
           uintVector num_replicates,
           const unsigned int seed) : msa(std::move(msa)),
                                      persite_loglh(std::move(loglh_matrices)),
                                      p_values(persite_loglh.size()),
                                      error_values(persite_loglh.size()),
                                      finished(false),
                                      scales(std::move(scales)),
                                      num_replicates(std::move(num_replicates)),
                                      num_trees(persite_loglh.size()),
                                      seed(seed),
                                      pvalue_cutoff(AU_DEFAULT_CUTOFF) {
    }

    // custom move constructor
    AuTest(AuTest &&other) noexcept : msa(std::move(other.msa)),
                                      persite_loglh(std::move(other.persite_loglh)),
                                      test_statistics(other.test_statistics),
                                      normalized_statistics(other.normalized_statistics),
                                      replicate_weights(std::move(other.replicate_weights)),
                                      replicate_maximum(std::move(other.replicate_maximum)),
                                      p_values(std::move(other.p_values)),
                                      finished(other.finished),
                                      scales(std::move(other.scales)),
                                      num_replicates(std::move(other.num_replicates)),
                                      num_trees(other.num_trees),
                                      seed(other.seed),
                                      pvalue_cutoff(other.pvalue_cutoff) {
        other.test_statistics = nullptr;
        other.normalized_statistics = nullptr;
        other.replicate_weights.clear();
        other.replicate_maximum.clear();
    }

    AuTest &operator=(AuTest &&other) noexcept {
        if (this == &other)
            return *this;
        msa = std::move(other.msa);
        persite_loglh = std::move(other.persite_loglh);
        p_values = std::move(other.p_values);
        finished = other.finished;
        seed = other.seed;
        pvalue_cutoff = other.pvalue_cutoff;

        // it is imperative that the other object has the correct dimensions as the destructor relies on it
        std::swap(num_trees, other.num_trees);
        std::swap(scales, other.scales);
        std::swap(num_replicates, other.num_replicates);

        std::swap(other.test_statistics, this->test_statistics);
        std::swap(other.normalized_statistics, this->normalized_statistics);
        std::swap(other.replicate_weights, this->replicate_weights);
        std::swap(other.replicate_maximum, this->replicate_maximum);

        return *this;
    }


    virtual ~AuTest() {
        free_test_statistics();
    }

    // disable copy-construction and assignment, since we are guarding a C-style allocation
    AuTest(const AuTest &) = delete;

    AuTest &operator=(const AuTest &) = delete;

    /**
     * Add space for more input sequences than those given in the constructor. This method must be called before
     * `allocate_test_statistics` is called.
     *
     * @param num_inputs additional inputs to reserve space for
     */
    void with_headroom(unsigned int num_inputs);

    /**
     * Replace a range of the input likelihood vectors for this AU-Test with new vectors.
     * Input vectors are contiguously replaced starting from the given index.
     * This method will also clear the relevant parts of the test statistics.
     * If the input vectors are replaced incompletely, but the test statistics are finalized inplace, they need to be
     * cleared manually.
     *
     * @param start_index the tree in the input tree list where to start replacing
     * @param new_vectors the per-site log-likelihood matrices of the new trees
     */
    void replace_persite_loglh(unsigned int start_index, const std::vector<std::vector<const double *> > &new_vectors);

    /**
     *  Allocate the test statistic arrays for bootstrap replicates for all trees.
     *
     *  @param inplace if true, normalized statistics are stored in-place in the statistics array, overwriting
     *  bootstrap replicates.
     *  @param keep_weights if true, additional space is allocated to store the bootstrap weights. This is useful when
     *  the instance is run multiple times from the same seed, to save regenerating the bootstrap selection.
     */
    void allocate_test_statistics(bool inplace = true, bool keep_weights = false);

    /**
     * Run the RELL bootstrapping on the per-site log-likelihood vectors assigned to this instance.
     * Since the test assumes that no fine-grained parallelization happens across MPI ranks, the vectors are all
     * complete.
     *
     * @param num_rows how many trees to run bootstrap for. This should match `num_trees` given to the constructor,
     *                  except if the method is called with `offset` to run partial bootstraps in parallel
     * @param offset    offset in the tree array. The function will run bootstrap for all trees in the range
     *                  `offset..offset + num_trees` (exclusive).
     */
    void run_bootstrap(size_t num_rows, size_t offset = 0);

    /**
     * First part of the normalization step. This cannot be parallelized, so master thread needs to call this alone,
     * before all threads can call `calculate_bp_distributions` in parallel.
     * If this thread doesn't need to be called in parallel, it and `calculate_bp_distributions` can be replaced by
     * a single call to `normalize_test_statistics`.
     *
     * @param tree_count the number of trees participating in the maximum, all trees beyond this number are ignored in
     * the replicate vectors.
     */
    void calculate_maximum(unsigned int tree_count);

    /**
     * Second step of the normalization step. This can be run in parallel. If the normalization is run single-threaded,
     * `finalize_test_statistics()` can be called rather than calling `calculate_maximum()` and
     * `calculate_bp_distributions()` individually.
     *
     * @param offset the tree number the current thread starts at
     * @param tree_count the number of trees the current thread is supposed to calculate
     */
    void calculate_bp_distributions(size_t offset, size_t tree_count);

    /**
     * Free the scratch space allocated in `calculate_maximum`.
     */
    void free_maximum();

    /**
     * Run the normalization step. This can only be done on the entire replicate matrix, it cannot be called on partial
     * matrices, so before this is called (on the master thread), all other threads need to be done.
     *
     * This is a single-threaded convenience function. To run final normalization in parallel, call
     * `calculate_maximum()` from the master thread, `calculate_bp_distributions(o, n)` from all threads with non-overlapping
     * intervals, and then `free_maximum()` from the master thread.
     */
    void normalize_test_statistics(unsigned int tree_count);

    /**
     * Reset the test statistics to be able to re-run bootstrapping.
     * This doesn't affect the normalized statistics, because those are overwritten by subsequent calls to
     * finalize_test_statistics. Only the bootstrap replicates are additive between subsequent calls.
     */
    void reset_test_statistics();

    /**
     * Calculate the p-values from the previously generated bootstrap replicates.
     * These are cheap to compute compared to bootstrapping, but require finalized test statistics, so they can either
     * be calculated on the master worker which holds all bootstrap matrices, or the bootstrap matrices need to be
     * broadcasted to other workers.
     */
    void calculate_p_values(unsigned int tree_count);

    /**
     * Free the allocated statistics without freeing the AuTest instance.
     * If the AuTest instance is freed, this function is called automatically, so it is not mandatory to call it.
     */
    void free_test_statistics();

    /**
     * Get the finished p-values after calling `calculate_p_values`.
     *
     * @return A vector of p values, in the order of the rows of the persite log-likelihood matrix
     */
    [[nodiscard]] const doubleVector &get_p_values() const;

    /**
     * Get the standard deviation of p values after calling `calculate_p_values`.
     *
     * @return A vector of error values, in the order of the rows of the persite log-likelihood matrix
     */
    [[nodiscard]] const doubleVector &get_error_values() const;

    /**
     * @return p-value for the tree `tree_num`
     */
    [[nodiscard]] double p_value(unsigned int tree_num) const;

    /**
     * @return log-likelihood for the tree `tree_num`
     */
    [[nodiscard]] double loglh(unsigned int tree_num) const;

    /**
     * Check if the tree belongs to the plausible set (= topology can not be excluded with confidence)
     *
     * @return true if the p-value for `tree_num` is above the significance cutoff (default: 0.05)
     */
    [[nodiscard]] bool is_plausible(unsigned int tree_num) const;

    /**
     * @return true, if the p-values have been calculated
     */
    [[nodiscard]] bool is_finished() const;

    [[nodiscard]] double significance_cutoff() const { return pvalue_cutoff; }

    void significance_cutoff(const double cutoff) { pvalue_cutoff = cutoff; }

    /**
     * How many input log-likelihood sequences does this test-instance have
     */
    [[nodiscard]] unsigned int num_inputs() const { return num_trees; }

private:
    /**
     * Shared pointer to the input MSA to obtain site weights and dimensions during bootstrapping.
     */
    std::shared_ptr<PartitionedMSA> msa;

    /**
     * A vector containing one per-site log-likelihood vector per partition of each input tree
     */
    std::vector<std::vector<const double *> > persite_loglh;

    /**
     * The bootstrap test statistics as generated by `run_bootstrap` and finalized by `finalize_test_statistics`.
     * When these change, the `p_values` become invalidated until `calculate_p_values` is called.
     */
    double **test_statistics = nullptr;

    /**
     * The normalized test statistics generated by a call to normalize_test_statistics
     */
    double **normalized_statistics = nullptr;

    /**
     * Matrices containing the bootstrap weights, which result in the bootstrap replicates when multiplied with the
     * per-site likelihoods.
     */
    std::vector<double ***> replicate_weights;

    /**
     * Scratch vector for calculating the replicate maximum likelihoods before calculating the bp distributions.
     * This has to be a nullptr before calling `calculate_maximum` and after calling `calculate_bp_distributions`,
     * otherwise something was called in the wrong order.
     */
    std::vector<double *> replicate_maximum;

    /**
     * The finished AU test p values, which are calculated by `calculate_p_values`. These values are invalid as long
     * as `finished` is false.
     */
    doubleVector p_values;

    /**
     * The finished AU standard error values, which give the uncertainty of the AU model fit, i.e. by how much the
     * p-value will vary when run on different seeds.
     */
    doubleVector error_values;

    /**
     * True if calculate_p_values has been called and the test statistics have not been changed since then
     */
    bool finished;

    /**
     * Scaling factors for the multiscale bootstrap
     */
    doubleVector scales;

    /**
     * Number of bootstrap replicates to generate for each individual scaling factor
     */
    uintVector num_replicates;

    /**
     * Number of input trees
     */
    unsigned int num_trees;

    /**
     * Random seed
     */
    unsigned int seed;

    /**
     * P-value cutoff for statistical significance (default: 0.05)
     */
    double pvalue_cutoff;
};

class AuTestRunner {
public:
    explicit AuTestRunner(const unsigned int participating_threads) : barrier(participating_threads) {
    }

    virtual ~AuTestRunner() = default;

    AuTestRunner(const AuTestRunner &other) = delete;

    AuTestRunner(AuTestRunner &&other) noexcept = default;

    AuTestRunner & operator=(const AuTestRunner &other) = delete;

    AuTestRunner & operator=(AuTestRunner &&other) noexcept = default;

    virtual void run_test(const unsigned int thread_id) {
        assert(thread_id < barrier.threads_required());
        if (!this->test_instance) {
            throw RaxmlException("The AuTest instance has not been initialized");
        }

        const auto assignment = get_thread_assignment(thread_id);

        if (!assignment.empty()) {
            this->test_instance->run_bootstrap(assignment.size(), assignment.front());
        }
        barrier.enter();

        if (thread_id == 0) {
            this->test_instance->calculate_maximum(filtered_persite_vectors.size());
        }
        barrier.enter();

        if (!assignment.empty()) {
            this->test_instance->calculate_bp_distributions(assignment.front(), assignment.size());
        }
        barrier.enter();

        if (thread_id == 0) {
            this->test_instance->free_maximum();
            this->test_instance->calculate_p_values(filtered_persite_vectors.size());
        }
    }

    [[nodiscard]] virtual bool is_finished() const {
        return test_instance->is_finished();
    }

    [[nodiscard]] virtual double p_value(const unsigned int index) const {
        assert(index < num_input_sequences);
        return test_instance->p_value(external_to_internal.find(index)->second);
    }

    [[nodiscard]] virtual doubleVector get_p_values() const {
        auto &internal_values = test_instance->get_p_values();
        auto mapped_values = doubleVector(num_input_sequences);
        for (size_t ext = 0; ext < num_input_sequences; ext++) {
            mapped_values[ext] = internal_values[external_to_internal.find(ext)->second];
        }

        return mapped_values;
    }

    [[nodiscard]] virtual doubleVector get_error_values() const {
        auto &internal_values = test_instance->get_error_values();
        auto mapped_values = doubleVector(num_input_sequences);
        for (size_t ext = 0; ext < num_input_sequences; ext++) {
            mapped_values[ext] = internal_values[external_to_internal.find(ext)->second];
        }

        return mapped_values;
    }

    [[nodiscard]] virtual bool is_plausible(const unsigned int index) const {
        assert(index < num_input_sequences);
        return test_instance->is_plausible(external_to_internal.find(index)->second);
    }

    [[nodiscard]] double loglh(unsigned int index) const {
        return test_instance->loglh(external_to_internal.find(index)->second);
    }

    [[nodiscard]] double significance_cutoff() const { return test_instance->significance_cutoff(); }

    void significance_cutoff(const double cutoff) { test_instance->significance_cutoff(cutoff); }

protected:
    /**
     * A copy of the persite log-likelihood vectors as inside the test instance.
     * The copy is not deep. We use this to keep track of the vectors participating in the test without
     * changing the size of the allocation inside the AuTest.
     */
    std::vector<std::vector<const double *>> filtered_persite_vectors;

    /**
     * Static AuTest instance. It contains deduplicated sequences and does not know about filtering, or changing the
     * number of participating trees.
     */
    std::unique_ptr<AuTest> test_instance;

    /**
     * Barrier used during the AuTest. Since we do not know if all global threads participate in the test, we use
     * a custom barrier.
     */
    SmartBarrier barrier;

    /**
     * Number of sequences in the AuTest from the perspective of the caller. Includes sequences filtered out as
     * duplicates.
     */
    unsigned int num_input_sequences = 0;

    /**
     * Maps the input IDs of the caller to the internal filtered IDs in the test instance
     */
    std::unordered_map<unsigned int, unsigned int> external_to_internal;

    /**
     * Test if two persite log likelihood vectors are the same within a negligible epsilon.
     */
    static bool persite_lnl_equal(const std::vector<doubleVector> &vector, const std::vector<const double *> &other) {
        for (size_t part_id = 0; part_id < vector.size(); part_id++) {
            auto &partition = vector[part_id];

            for (size_t pattern_id = 0; pattern_id < partition.size(); pattern_id++) {
                if (std::abs(partition[pattern_id] - other[part_id][pattern_id]) > 1E-5) {
                    return false;
                }
            }
        }
        return true;
    }

    /**
     * Append pointers to the entries in persite_loglh to the back of loglh_matrices.
     */
    void append_persite_lnl_vectors(
        const std::vector<std::vector<doubleVector> > &persite_loglh
    ) {
        for (const auto & vector : persite_loglh) {
            bool skip = false;

            for (size_t compare = 0; compare < filtered_persite_vectors.size(); compare++) {
                if (persite_lnl_equal(vector, filtered_persite_vectors[compare])) {
                    LOG_INFO << "Vector " << num_input_sequences << " found to be identical to vector " << external_to_internal[compare] << ". Removing from test." << std::endl;
                    external_to_internal[num_input_sequences] = compare;
                    skip = true;
                    break;
                }
            }

            if (!skip) {
                std::vector<const double *> partition_loglh;
                partition_loglh.reserve(vector.size());
                for (auto &partition: vector) {
                    partition_loglh.push_back(partition.data());
                }

                external_to_internal[num_input_sequences] = filtered_persite_vectors.size();
                filtered_persite_vectors.push_back(partition_loglh);
            }

            num_input_sequences += 1;
        }
    }

    /**
     * Assign some of the input sequences to the current thread.
     *
     * @param thread_id current id of the thread, relative to the participating thread group
     * @return an assignment of input sequences to the current thread. Contiguous in best-effort manor, but not guaranteed
     * to be so
     */
    [[nodiscard]] std::vector<size_t> get_thread_assignment(const unsigned int thread_id) const {
        IDVector work(filtered_persite_vectors.size(), 0);
        std::iota(work.begin(), work.end(), 0);
        ContiguousCoarseLoadBalancer load_balancer{};
        return load_balancer.get_proc_assignments(work, barrier.threads_required(), thread_id);
    }
};

class OneshotAuTestRunner : public AuTestRunner {
public:
    OneshotAuTestRunner(const std::shared_ptr<PartitionedMSA> &msa,
                        const std::vector<std::vector<doubleVector> > &persite_loglh,
                        const unsigned int num_replicates,
                        const unsigned int seed,
                        const unsigned int participating_threads) : AuTestRunner(participating_threads) {

        append_persite_lnl_vectors(persite_loglh);
        test_instance = std::make_unique<AuTest>(msa, filtered_persite_vectors, num_replicates, seed);
        test_instance->allocate_test_statistics(true, false);
    }
};

class RepeatableAuTestRunner : public AuTestRunner {
public:
    explicit RepeatableAuTestRunner(const std::shared_ptr<PartitionedMSA> &msa,
                                    const std::vector<std::vector<doubleVector> > &reference_loglh_matrix,
                                    const unsigned int headroom,
                                    const doubleVector &scales,
                                    const uintVector &num_replicates,
                                    const unsigned int seed,
                                    const unsigned int participating_threads)
        : AuTestRunner(participating_threads) {
        append_persite_lnl_vectors(reference_loglh_matrix);
        bootstrapped.resize(filtered_persite_vectors.size(), 0);

        test_instance = std::make_unique<AuTest>(msa, filtered_persite_vectors, scales, num_replicates, seed);
        test_instance->with_headroom(headroom);
        test_instance->allocate_test_statistics(false, true);
    }

    ~RepeatableAuTestRunner() override = default;

    RepeatableAuTestRunner(const RepeatableAuTestRunner &other) = delete;

    RepeatableAuTestRunner(RepeatableAuTestRunner &&other) noexcept = default;

    RepeatableAuTestRunner & operator=(const RepeatableAuTestRunner &other) = delete;

    RepeatableAuTestRunner & operator=(RepeatableAuTestRunner &&other) noexcept = default;

    void run_test(const unsigned thread_id) override {
        barrier.enter();

        IDVector work;
        for (size_t i = 0; i < bootstrapped.size(); i++) {
            if (bootstrapped[i] == 0) {
                work.push_back(i);
                // the non-bootstrapped sequences should be contiguous
                assert(work.size() == 1 || *(work.end() - 2) == i - 1);
            }
        }
        ContiguousCoarseLoadBalancer load_balancer{};
        auto assignment = load_balancer.get_proc_assignments(work, barrier.threads_required(), thread_id);

        // wait until every thread has an assignment, because we will edit the bootstrapped vector after.
        barrier.enter();

        if (!assignment.empty()) {
            this->test_instance->run_bootstrap(assignment.size(), assignment.front());
                // mark those inputs that were bootstrapped as initialized
            for (auto i = assignment.front(); i < assignment.front() + assignment.size(); i++)
                bootstrapped[i] = 1;
        }
        barrier.enter();

        if (thread_id == 0) {
            this->test_instance->calculate_maximum(filtered_persite_vectors.size());
        }
        barrier.enter();

        assignment = get_thread_assignment(thread_id);
        if (!assignment.empty()) {
            this->test_instance->calculate_bp_distributions(assignment.front(), assignment.size());
        }
        barrier.enter();

        if (thread_id == 0) {
            this->test_instance->free_maximum();
            this->test_instance->calculate_p_values(filtered_persite_vectors.size());
        }
    }

    virtual void replace_reference_set(const unsigned int start_index, const std::vector<std::vector<doubleVector>> &new_vectors) {
        assert(start_index <= num_input_sequences);
        const auto internal_index = start_index == num_input_sequences ? filtered_persite_vectors.size() : external_to_internal.find(start_index)->second;

        // throw out old reference set
        filtered_persite_vectors.resize(internal_index);
        num_input_sequences = start_index;

        // deduplicate and append new vectors
        append_persite_lnl_vectors(new_vectors);

        // create a vector view of the newly appended vectors
        std::vector<std::vector<const double *>> new_persite_vectors;
        for (size_t i = internal_index; i < filtered_persite_vectors.size(); i++) {
            new_persite_vectors.push_back(filtered_persite_vectors[i]);
        }

        test_instance->replace_persite_loglh(internal_index, new_persite_vectors);

        // reset bootstrapped array
        bootstrapped.resize(internal_index);
        bootstrapped.resize(filtered_persite_vectors.size(), 0);
    }

protected:
    std::vector<uint8_t> bootstrapped;
};

#endif //RAXML_AUTEST_HPP_
