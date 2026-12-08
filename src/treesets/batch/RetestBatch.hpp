#ifndef RAXML_NG_RETESTBATCH_HPP
#define RAXML_NG_RETESTBATCH_HPP

#include <utility>
#include <vector>

#include "SharedBatchResources.hpp"
#include "../../pool/Threadpool.hpp"
#include "../../Tree.hpp"
#include "../../types.hpp"

/**
 * A special kind of batch that re-tests existing trees with a more precise AU test.
 */
class RetestBatch {
public:
    RetestBatch(const std::shared_ptr<SharedBatchResources> &resources,
                std::vector<Tree> trees,
                std::vector<std::vector<doubleVector> > persite_lnl
    ) : resources(resources),
        trees(std::move(trees)),
        persite_lnl(std::move(persite_lnl)),
        reference_tree_count(this->resources->get_reference_persite_loglh().size()),
        p_values(this->trees.size()),
        error_values(this->trees.size()) {
    }

    /**
     * Run a thorough AU test over the trees in the batch.
     *
     * @param context thread group context
     * @param worker_id thread group worker id
     * @param thread_id thread group thread id
     */
    void run_test(const TaskGroup &context, unsigned int worker_id, unsigned int thread_id);

    /**
     * Number of trees in the batch
     */
    [[nodiscard]] unsigned int get_batch_size() const {
        return this->trees.size();
    }

    /**
     * Get the tree's p-value.
     */
    [[nodiscard]] double get_p_value(unsigned int tree_index) const;

    /**
     * Get the tree's p-values' standard error from the AU model fit
     */
    [[nodiscard]] double get_err_value(unsigned int tree_index) const;

    /**
     * Get the tree from the batch
     */
    [[nodiscard]] const Tree &get_tree(unsigned int tree_index) const;

protected:
    /**
     * Access to shared resources (like the AU test instance) and hyperparameters.
     */
    std::shared_ptr<SharedBatchResources> resources;

    /**
     * The trees that are being re-tested. The batch does not need them, but keeps ownership.
     */
    std::vector<Tree> trees;

    /**
     * The pre-calculated per-site log-likelihoods of the trees.
     * Those have been taken out the batches that originally inferred the trees.
     */
    std::vector<std::vector<doubleVector> > persite_lnl;

    /**
     * How many reference trees exist in the AU test instances.
     */
    unsigned int reference_tree_count;

    /**
     * Vector for the final p-values
     */
    doubleVector p_values;

    /**
     * Vector for the final error values
     */
    doubleVector error_values;
};


#endif //RAXML_NG_RETESTBATCH_HPP
