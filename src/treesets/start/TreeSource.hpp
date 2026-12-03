#ifndef RAXML_NG_TREESOURCE_HPP
#define RAXML_NG_TREESOURCE_HPP

#include <optional>
#include "../../pool/SmartBarrier.hpp"
#include "../../Tree.hpp"

class ConstTreeRange;

// forward declaration of RaxmlInstance
struct RaxmlInstance;

class TreeSource {
public:
    virtual ~TreeSource() = default;

    /**
     * Ensure that at least `required_trees` trees are available in the tree source, including reserved trees.
     *
     * @param instance the static raxml instance required for tree generation
     * @param barrier a barrier for all threads involved in the tree generation
     * @param threads_per_worker how many threads are assigned to each worker
     * @param worker_id the barrier-local worker id. One worker must have id 0
     * @param thread_id the worker-local thread id. One thread per worker must have id 0.
     * @param required_trees the number of trees that must be available in the tree list at minimum.
     */
    virtual bool ensure(const RaxmlInstance &instance, const SmartBarrier &barrier, unsigned int threads_per_worker, unsigned int worker_id, unsigned int thread_id, unsigned int required_trees) = 0;

    /**
     * Obtain `num_trees` tree topology from the source with multiple threads at once.
     * If not enough trees are present, some threads may generate new ones.
     */
    virtual std::optional<std::tuple<unsigned int, unsigned int>> consume_batch(
        const RaxmlInstance &instance, const SmartBarrier &barrier, unsigned int threads_per_worker,
        unsigned int worker_id, unsigned int thread_id, unsigned int num_trees);

    /**
     * Copy the tree at the given tree id to the target reference
     */
    virtual void copy_tree(Tree &target, unsigned int tree_id) const;

    /**
     * @return mean estimate of time spent per tree on parsimony
     */
    [[nodiscard]] virtual double amortized_time(unsigned int batch_size) const = 0;

    /**
     * The master thread of the current cohort (i.e. thread where worker_id and thread_id is 0) locks the mutex for
     * the reserve counter, and every other thread waits for them.
     *
     * @param barrier a barrier for all threads involved in the modification of the reserve counter
     * @param worker_id the worker-id of the local thread, exactly one worker (potentially multiple threads) must have worker id 0
     * @param thread_id the worker-local thread id of the local thread, exactly one thread in each worker must have id 0
     * @param num_trees how many trees shall be reserved
     */
    unsigned int acquire_reservation(const SmartBarrier &barrier, unsigned int worker_id, unsigned int thread_id, unsigned int num_trees);

    [[nodiscard]] std::deque<Tree>::const_iterator begin() const;

    [[nodiscard]] std::deque<Tree>::const_iterator end() const;

    [[nodiscard]] ConstTreeRange range(size_t start, size_t end) const;

    /**
     * @return Number of all trees, reserved or not, in the tree source.
     */
    [[nodiscard]] size_t total_trees() const;

protected:
    /**
     * A list of (pre-generated) tree topologies. The topologies can be used as starting trees (consuming them) or in
     * heuristics that do not use them as a starting tree for inference, in which case consumption is not necessary,
     * and ML heuristics can reuse those trees.
     */
    std::deque<Tree> tree_list = {};

    /**
     * Temporary list used during tree generation. Is a class field because of shared access.
     */
    std::vector<TreeList> local_lists = {};

    /**
     * Cursor within the treelist to demarc the boundary of yet-unconsumed tree topologies.
     */
    unsigned int tree_cursor = 0;

    /**
     * A mutex that the master-thread must hold during modification of the tree list cursor
     */
    std::unique_ptr<std::mutex> tree_reserve_mutex = std::make_unique<std::mutex>();
};

class ConstTreeRange {

public:
    ConstTreeRange(TreeSource const &source, const size_t start_index, const size_t end_index): source(source), start_index(start_index), end_index(end_index) {
        assert(start_index <= end_index);
    }

    [[nodiscard]] std::deque<Tree>::const_iterator begin() const;

    [[nodiscard]] std::deque<Tree>::const_iterator end() const;

    [[nodiscard]] size_t size() const;

    Tree const &operator[](size_t index) const;

protected:
    TreeSource const &source;
    size_t start_index;
    size_t end_index;
};

#endif //RAXML_NG_TREESOURCE_HPP
