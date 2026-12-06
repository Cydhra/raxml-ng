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
           const std::vector<std::vector<doubleVector> > &persite_loglh,
           const unsigned int num_reps_per_run,
           const unsigned int seed) : AuTest(msa, make_persite_vec(persite_loglh),
                                             AU_DEFAULT_SCALES, uintVector(AU_DEFAULT_RUNS, num_reps_per_run), seed) {
    }

    /** AU test with custom scaling factors and replication numbers per scale. */
    AuTest(const std::shared_ptr<PartitionedMSA> &msa,
           const std::vector<std::vector<doubleVector> > &persite_loglh,
           const doubleVector &scales,
           const uintVector &num_replicates,
           const unsigned int seed) : AuTest(msa, make_persite_vec(persite_loglh), scales, num_replicates, seed) {
    }

    /** AU test combining two vectors of site likelihoods to compare two sets of trees. */
    AuTest(const std::shared_ptr<PartitionedMSA> &msa,
           const std::vector<std::vector<doubleVector> > &reference_loglh_matrix,
           const std::vector<std::vector<doubleVector> > &comparison_loglh_matrix,
           const doubleVector &scales,
           const uintVector &num_replicates,
           const unsigned int seed) : AuTest(msa, combine_persite_vec(reference_loglh_matrix, comparison_loglh_matrix),
                                             scales,
                                             num_replicates, seed) {
    }

    AuTest(std::shared_ptr<PartitionedMSA> msa,
           std::vector<std::vector<const double *> > loglh_matrices,
           doubleVector scales,
           uintVector num_replicates,
           const unsigned int seed) : msa(std::move(msa)),
                                      persite_loglh(std::move(loglh_matrices)),
                                      test_statistics(nullptr),
                                      normalized_statistics(nullptr),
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
     * Replace a range of the input likelihood vectors for this AU-Test with new vectors.
     * Input vectors are contiguously replaced starting from the given index.
     * This method will also clear the relevant parts of the test statistics.
     * If the input vectors are replaced incompletely, but the test statistics are finalized inplace, they need to be
     * cleared manually.
     *
     * @param start_index the tree in the input tree list where to start replacing
     * @param new_vectors the per-site log-likelihood matrices of the new trees
     */
    void replace_persite_loglh(unsigned int start_index, const std::vector<std::vector<doubleVector> > &new_vectors);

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
     */
    void calculate_maximum();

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
    void normalize_test_statistics();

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
    void calculate_p_values();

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
    double **test_statistics;

    /**
     * The normalized test statistics generated by a call to normalize_test_statistics
     */
    double **normalized_statistics;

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

    /**
     * Construct arrays of raw pointers from a persite_loglh matrix array, where each matrix gets turned into a linear
     * array of pointers onto the matrix rows.
     * This prepares the per-partition matrices as double** parameters for coraxlib, and allows us to flexibly combine
     * per-site log-likelihood vectors from various sources.
     * @param persite_loglh a list of vectors (one per tree search) of vectors (one per partition)
     *                      of per-site log-likelihoods
     * @return a vector of double** pointers.
     */
    static std::vector<std::vector<const double *> > make_persite_vec(
        const std::vector<std::vector<doubleVector> > &persite_loglh) {
        std::vector<std::vector<const double *> > loglh_matrices;
        loglh_matrices.reserve(persite_loglh.size());

        append_persite_lnl_vectors(loglh_matrices, persite_loglh);

        return loglh_matrices;
    }

    /**
     * Construct arrays of raw pointers from a persite_loglh matrix array, where each matrix gets turned into a linear
     * array of pointers onto the matrix rows.
     * This prepares the per-partition matrices as double** parameters for coraxlib, and allows us to flexibly combine
     * per-site log-likelihood vectors from various sources.
     *
     * @param first the first vector of per-site log-likelihood vectors
     * @param second the second vector of per-site log-likelihood vectors that gets appended to the matrix
     * @return a vector of double** pointers.
     */
    static std::vector<std::vector<const double *> > combine_persite_vec(
        const std::vector<std::vector<doubleVector> > &first,
        const std::vector<std::vector<doubleVector> > &second) {
        std::vector<std::vector<const double *> > loglh_matrices;

        loglh_matrices.reserve(first.size() + second.size());

        append_persite_lnl_vectors(loglh_matrices, first);
        append_persite_lnl_vectors(loglh_matrices, second);

        return loglh_matrices;
    }

    /**
     * Append pointers to the entries in persite_loglh to the back of loglh_matrices.
     */
    static void append_persite_lnl_vectors(
        std::vector<std::vector<const double *> > &loglh_matrices,
        const std::vector<std::vector<doubleVector> > &persite_loglh
    ) {
        for (auto &partitions: persite_loglh) {
            std::vector<const double *> partition_logh;
            partition_logh.reserve(partitions.size());
            for (auto &partition: partitions) {
                partition_logh.push_back(partition.data());
            }
            loglh_matrices.push_back(partition_logh);
        }
    }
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
            this->test_instance->calculate_maximum();
        }
        barrier.enter();

        this->test_instance->calculate_bp_distributions(assignment.front(), assignment.size());
        barrier.enter();

        if (thread_id == 0) {
            this->test_instance->free_maximum();
            this->test_instance->calculate_p_values();
        }
    }

    [[nodiscard]] virtual bool is_finished() const {
        return test_instance->is_finished();
    }

    [[nodiscard]] virtual const doubleVector &get_p_values() const {
        return test_instance->get_p_values();
    }

    [[nodiscard]] AuTest &get_test_instance() const {
        return *test_instance;
    }

protected:
    std::unique_ptr<AuTest> test_instance;

    SmartBarrier barrier;

    /**
     * Assign some of the input sequences to the current thread.
     *
     * @param thread_id current id of the thread, relative to the participating thread group
     * @return an assignment of input sequences to the current thread. Contiguous in best-effort manor, but not guaranteed
     * to be so
     */
    [[nodiscard]] std::vector<size_t> get_thread_assignment(const unsigned int thread_id) const {
        IDVector work(test_instance->num_inputs(), 0);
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
        test_instance = std::make_unique<AuTest>(msa, persite_loglh, num_replicates, seed);
        test_instance->allocate_test_statistics(true, false);
    }
};

class RepeatableAuTestRunner : public AuTestRunner {
public:
    explicit RepeatableAuTestRunner(const std::shared_ptr<PartitionedMSA> &msa,
                                    const std::vector<std::vector<doubleVector> > &reference_loglh_matrix,
                                    const std::vector<std::vector<doubleVector> > &comparison_loglh_matrix,
                                    const doubleVector &scales,
                                    const uintVector &num_replicates,
                                    const unsigned int seed,
                                    const unsigned int participating_threads)
        : AuTestRunner(participating_threads),
          bootstrapped(reference_loglh_matrix.size() + comparison_loglh_matrix.size(), 0) {
        test_instance = std::make_unique<AuTest>(msa, reference_loglh_matrix, comparison_loglh_matrix, scales, num_replicates, seed);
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
            }
        }
        ContiguousCoarseLoadBalancer load_balancer{};
        auto assignment = load_balancer.get_proc_assignments(work, barrier.threads_required(), thread_id);

        // wait until every thread has an assignment, because we will edit the bootstrapped vector after.
        barrier.enter();

        if (!assignment.empty()) {
            auto iter = assignment.begin();

            // run bootstrap for contiguous slices of the input
            while (iter != assignment.end()) {
                auto offset = *iter;
                unsigned int slice = 1;

                // find a contiguous slice
                while (iter + slice != assignment.end() && *(iter + slice) == *(iter + slice - 1) + 1)
                    slice += 1;
                iter += slice;

                this->test_instance->run_bootstrap(slice, offset);

                // mark those inputs that were bootstrapped as initialized
                for (auto i = offset; i < offset + slice; i++)
                    bootstrapped[i] = 1;
            }
        }
        barrier.enter();

        // TODO the rest of the code assumes that we bootstrapped everything without leaving holes
        if (thread_id == 0) {
            this->test_instance->calculate_maximum();
        }
        barrier.enter();

        assignment = get_thread_assignment(thread_id);
        if (!assignment.empty()) {
            this->test_instance->calculate_bp_distributions(assignment.front(), assignment.size());
        }
        barrier.enter();

        if (thread_id == 0) {
            this->test_instance->free_maximum();
            this->test_instance->calculate_p_values();
        }
    }

    virtual void replace_persite_loglh(const unsigned int start_index, const std::vector<std::vector<doubleVector>> &new_vectors) {
        test_instance->replace_persite_loglh(start_index, new_vectors);
        for (size_t i = start_index; i < start_index + new_vectors.size(); i++) {
            bootstrapped[i] = 0;
        }
    }

protected:
    std::vector<uint8_t> bootstrapped;
};

#endif //RAXML_AUTEST_HPP_
