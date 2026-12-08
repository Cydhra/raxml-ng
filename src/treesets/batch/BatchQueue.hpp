#ifndef RAXML_BATCHQUEUE_HPP_
#define RAXML_BATCHQUEUE_HPP_

#include "RetestBatch.hpp"
#include "TunedBatch.hpp"
#include "SharedBatchResources.hpp"

// forward declaration of RaxmlInstance
struct RaxmlInstance;

/**
 * Central resource management for batches:
 * Each batch requires starting trees, and batches should be reused if possible
 */
class BatchQueue {
public:
    BatchQueue(std::shared_ptr<SharedBatchResources> resources,
               LoadBalancer &load_balancer,
               const unsigned int batch_size) : resources(std::move(resources)),
                                                load_balancer(load_balancer),
                                                batch_size(batch_size) {
    }

    /**
     * How often the queue should try to reuse a batch before finalizing it.
     */
    unsigned int max_reuse_attempts = 10;

    /**
     * Push-back `n` batches to the end of the batch vector, and infer starting trees for them.
     *
     * @return a pointer to the array of newly generated batches. The range [return_val, return_val + n] is a valid
     * range of TunedBatch instances.
     *
     * @param num_workers number of workers assigned to the batch
     * @param num_threads total number of threads (not per worker) assigned to the batch
     * @param lock proof that the calling thread is allowed to modify the batch list. Because this method does not
     * trigger any inference, it does not stall the queue.
     */
    TunedBatch &generate_batch(unsigned int num_workers, unsigned int num_threads,
                               const std::lock_guard<std::mutex> &lock);

    /**
     * Select a TunedBatch instance for inference with the given parameters.
     * If a previously inferred batch has potential for more plausible trees, and the parameters
     * are compatible with the parameters used for that batch before, that batch is returned.
     * Otherwise, a new batch is generated and returned.
     */
    TunedBatch &select_next_batch(const MetaParameters &current_parameters, unsigned int num_workers,
                                  unsigned int num_threads);


    std::optional<RetestBatch> select_next_retest();

    /**
     * Return a batch to the queue after inference is completed.
     */
    void finish_batch(TunedBatch &batch);

    /**
     * Finish a re-test batch and either move the trees to the plausible list or reject them
     */
    void finish_retest(const RetestBatch& batch);

    /**
     * Collect and get all plausible trees that have been inferred in the batch queue.
     * This also collects trees from unfinished batches.
     */
    [[nodiscard]] std::vector<Tree> const& plausible_trees();

    /**
     * @return the number of plausible trees found so far
     */
    unsigned int num_plausible_trees() const {
        return this->finalized_plausible_trees.size() + this->unfinished_plausible_trees;
    }

    /**
     * @returnt the number of inferred batches, finalized or not.
     */
    unsigned int num_batches() const {
        return this->batches.size();
    }

    unsigned int get_batch_size() const {
        return this->batch_size;
    }

    /**
     * @return read-only access to the batch vector
     */
    std::deque<TunedBatch> const &view_batches() const {
        return this->batches;
    }

protected:
    /**
     * Access to shared resources required for each batch
     */
    std::shared_ptr<SharedBatchResources> resources;

    /**
     * Reference to the user-configured fine-grained load balancer used by the main RAxML instance.
     */
    LoadBalancer &load_balancer;

    /**
     * List of all batches that are being inferred or were inferred by the optimizer.
     *
     * Some of the batches might already be finalized.
     * There is, however, no guarantee that the finalized batches are contiguous.
     *
     * This needs to be a deque rather than a vector because threads will hold references while elements are inserted,
     * so moving of existing elements must not happen.
     */
    std::deque<TunedBatch> batches;

    /**
     * A set of names of batches which have not been inferred or can be reused.
     */
    std::unordered_set<std::string> unfinished = {};

    /**
     * Because the inference of batches is parallel, and batches could be reused multiple times, the queue tracks
     * which batches are currently in-flight (meaning, there is currently a worker inferring trees for them).
     *
     * This maps the (unique) batch name to the index in the batch vector.
     * When a worker is done, the batch has to be removed from the in-flight map.
     */
    std::unordered_set<std::string> in_flight = {};

    /**
     * Tree topologies already declared plausible. These have been removed from batches, and will not need to be touched
     * again.
     */
    std::vector<Tree> finalized_plausible_trees;

    typedef struct UncertainTree {
        Tree info;
        std::vector<doubleVector> persite_lnl;
    } UncertainTree_t;

    /**
     * Tree topologies already declared plausible but which require a more thorough AU-Test again to confirm.
     */
    std::vector<UncertainTree_t> finalized_uncertain_trees;

    /**
     * Number of plausible trees in batches that are unfinished and thus could change again.
     */
    unsigned int unfinished_plausible_trees = 0;

    /**
     * Number of uncertain trees in batches that are unfinished and thus could change again.
     */
    unsigned int unfinished_uncertain_trees = 0;

    /**
     * The number of trees to generate per batch.
     */
    unsigned int batch_size;

    std::mutex batch_mutex;

    /**
     * Finalize a batch and add its plausible tree count to the total count
     *
     * @param batch tuned batch which is in the unfinished queue
     * @param guard proof that the caller is allowed to modify the batch queue
     */
    void finalize_batch(TunedBatch &batch, const std::lock_guard<std::mutex> &guard);
};


#endif //RAXML_BATCHQUEUE_HPP_
