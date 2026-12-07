#include "AuTest.hpp"

#include "../log.hpp"
#include "corax/statistics/au.h"
#include "corax/statistics/bootstrap.h"

const unsigned int AU_DEFAULT_RUNS = 10;
const doubleVector AU_DEFAULT_SCALES = {0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4};
const uintVector AU_DEFAULT_REPS = {10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000};
extern const double AU_DEFAULT_CUTOFF = 0.05;

void AuTest::with_headroom(const unsigned int num_inputs) {
    assert(this->test_statistics == nullptr);
    this->persite_loglh.resize(this->persite_loglh.size() + num_inputs);
    this->num_trees = persite_loglh.size();
    this->error_values.resize(persite_loglh.size());
    this->p_values.resize(persite_loglh.size());
}

void AuTest::replace_persite_loglh(const unsigned int start_index,
                                   const std::vector<std::vector<const double *> > &new_vectors) {
    assert(start_index + new_vectors.size() <= this->persite_loglh.size());
    finished = false;

    unsigned int current_index = start_index;
    for (auto &partitions: new_vectors) {
        this->persite_loglh[current_index++] = partitions;
    }

    for (unsigned int scale = 0; scale < scales.size(); scale++) {
        memset(&test_statistics[scale][start_index * num_replicates[scale]], 0,
               sizeof(double) * (this->persite_loglh.size() - start_index) * num_replicates[scale]);
    }
}

void AuTest::allocate_test_statistics(const bool inplace, const bool keep_weights) {
    if (!corax_RELL_allocate_multiscale_matrices(&test_statistics,
                                                 num_trees,
                                                 num_replicates.data(),
                                                 num_replicates.size())) {
        throw std::runtime_error("Failed to allocate memory for the AU test.");
    }

    if (inplace) {
        normalized_statistics = test_statistics;
    } else {
        if (!corax_RELL_allocate_multiscale_matrices(&normalized_statistics,
                                                     num_trees,
                                                     num_replicates.data(),
                                                     num_replicates.size())) {
            throw std::runtime_error("Failed to allocate memory for the AU test.");
        }
    }

    if (keep_weights) {
        const auto rstate = corax_random_create(seed);
        for (size_t part_id = 0; part_id < msa.get()->part_count(); part_id++) {
            const MSA &part_msa = msa.get()->part_msa(part_id);
            replicate_weights.push_back(nullptr);

            corax_RELL_initialize_weight_matrices(
                rstate,
                &replicate_weights[part_id],
                part_msa.num_sites(),
                part_msa.num_patterns(),
                part_msa.weights().data(),
                scales.data(),
                num_replicates.data(),
                scales.size()
            );
        }

        corax_random_destroy(rstate);
    }
}


void AuTest::run_bootstrap(const size_t num_rows, const size_t offset) {
    if (!test_statistics) {
        throw RaxmlException("AU test statistics were not allocated");
    }

    // reset random state to ensure reproducibility independent of previous events
    const auto rstate = corax_random_create(seed);

    // mark p values as dirty
    finished = false;

    // some debug information
    LOG_INFO_TS << "Run Bootstrapping (" << scales.size() << " x " << num_replicates[0] << " reps)... " << std::endl;

    // prepare matrix array with offset matrices
    // we collect subarray pointers in `test_statistics_views` and since corax expects double pointers,
    // we create another pointer array onto the subarrays in `test_statistics_pointers`
    std::vector<double *> test_statistics_views(scales.size(), nullptr);
    std::vector<double **> test_statistics_pointers(scales.size(), nullptr);

    for (unsigned int scale_id = 0; scale_id < scales.size(); scale_id++) {
        test_statistics_views[scale_id] = corax_RELL_submatrix(test_statistics[scale_id], offset,
                                                               num_replicates[scale_id]);
        test_statistics_pointers[scale_id] = &test_statistics_views[scale_id];
    }

    for (unsigned int part_id = 0; part_id < msa->part_count(); part_id++) {
        const MSA &part_msa = msa.get()->part_msa(part_id);

        // create a row of pointers for the per-site likelihoods
        std::vector<const double *> per_site_lnl_matrix;
        for (size_t i = offset; i < offset + num_rows; ++i) {
            per_site_lnl_matrix.push_back(persite_loglh[i][part_id]);
        }

        // add up the partial replicates of this partition into test_statistics
        // calling the method like this automatically adds partition replicates together, since the test_statistics
        // array is never cleared by the bootstrap method
        corax_RELL_multiscale_bootstrap(rstate,
                                        test_statistics_pointers.data(),
                                        replicate_weights.size() > part_id ? &replicate_weights[part_id] : nullptr,
                                        per_site_lnl_matrix.data(),
                                        part_msa.weights().data(),
                                        part_msa.num_sites(),
                                        part_msa.num_patterns(),
                                        num_rows,
                                        num_replicates.data(),
                                        scales.data(),
                                        scales.size());
    }

    // clean up
    corax_random_destroy(rstate);
}

void AuTest::calculate_maximum(const unsigned int tree_count) {
    LOG_INFO_TS << "Calculating test statistics" << std::endl;

    // mark p values as dirty
    finished = false;

    if (!replicate_maximum.empty()) {
        for (const auto pointer: replicate_maximum) {
            free(pointer);
        }

        throw RaxmlException("AuTest invalid state: replicate maximum likelihood vectors already exist.");
    }

    for (unsigned int id_scale = 0; id_scale < scales.size(); id_scale++) {
        replicate_maximum.push_back(nullptr);
        corax_find_replicate_maximum(test_statistics[id_scale], num_replicates[id_scale], tree_count,
                                     replicate_maximum.data() + id_scale);
    }
}

void AuTest::calculate_bp_distributions(const size_t offset, const size_t tree_count) {
    // mark p values as dirty
    finished = false;

    if (replicate_maximum.empty()) {
        throw RaxmlException(
            "AuTest invalid state: replicate maximum likelihood vectors do not exist. "
            "Call calculate_maximum() before calling calculate_bp_distributions().");
    }

    for (unsigned int id_scale = 0; id_scale < scales.size(); id_scale++) {
        corax_calculate_bp_distribution(test_statistics[id_scale], normalized_statistics[id_scale],
                                        num_replicates[id_scale], offset, tree_count, replicate_maximum[id_scale]);
    }
}

void AuTest::free_maximum() {
    if (replicate_maximum.empty()) {
        throw RaxmlException(
            "AuTest invalid state: replicate maximum likelihood vectors do not exist. Only call when using calculate_maximum().");
    }

    for (unsigned int id_scale = 0; id_scale < scales.size(); id_scale++) {
        free(replicate_maximum[id_scale]);
    }

    replicate_maximum.clear();
}

void AuTest::normalize_test_statistics(const unsigned int tree_count) {
    LOG_INFO_TS << "Calculating test statistics" << std::endl;
    for (unsigned int id_scale = 0; id_scale < scales.size(); id_scale++) {
        corax_normalize_lnl_bootstrap(test_statistics[id_scale], normalized_statistics[id_scale],
                                      num_replicates[id_scale], tree_count);
    }

    // mark p values as dirty
    finished = false;
}


void AuTest::calculate_p_values(const unsigned int tree_count) {
    if (!replicate_maximum.empty()) {
        throw RaxmlException(
            "AuTest invalid state: replicate maximum likelihood vectors were not freed. "
            "Call free_maximum() before calling calculate_p_values().");
    }

    LOG_INFO_TS << "Calculating " << tree_count << " p-values" << std::endl;
    // TODO handle fine-grained parallelization: after all workers have generated their bootstrap replicates, we need
    //  to collect them on a master-worker of all worker groups and add them there, and the master will do the AU test

    // find the scale closest to 1.0
    size_t best_index = 0;
    double best_score = fabs(1.0 - scales[best_index]);
    for (size_t scale_index = 0; scale_index < scales.size(); scale_index++) {
        if (best_score > fabs(1.0 - scales[scale_index])) {
            best_score = fabs(1.0 - scales[scale_index]);
            best_index = scale_index;
        }
    }

    for (unsigned int tree = 0; tree < tree_count; tree++) {
        double d, c;
        const int status = corax_au_p_value(normalized_statistics,
                                            tree,
                                            scales.data(),
                                            num_replicates.data(),
                                            scales.size(),
                                            corax_bootstrap_expectation(normalized_statistics[best_index],
                                                                        num_replicates[best_index], tree),
                                            &d,
                                            &c,
                                            &p_values[tree],
                                            &error_values[tree]);

        if (status == AU_MATH_ERROR) {
            LOG_WARN << "p-value for " << tree << ". tree is unstable." << std::endl;
        }

        LOG_DEBUG_TS << "p-value for " << tree << ". tree: " << p_values[tree] << std::endl;
    }

    // mark p values as finished
    finished = true;
}

void AuTest::free_test_statistics() {
    if (test_statistics) {
        // free individual matrices
        for (unsigned int i = 0; i < scales.size(); i++) {
            if (!test_statistics[i]) continue;
            free(test_statistics[i]);
        }
        free(test_statistics);
    }

    // if we have normalized statistics that are different from test statistics
    if (normalized_statistics && normalized_statistics != test_statistics) {
        for (unsigned int i = 0; i < scales.size(); i++) {
            if (!normalized_statistics[i]) continue;
            free(normalized_statistics[i]);
        }
        free(normalized_statistics);
    }

    for (auto &matrix: replicate_weights) {
        corax_RELL_delete_weight_matrices(&matrix, num_replicates.data(), scales.size());
    }

    // cleanup scratch space for maximum calculation if it exists
    for (auto vec: replicate_maximum) {
        free(vec);
    }

    test_statistics = nullptr;
    normalized_statistics = nullptr;
    replicate_weights.clear();
}

void AuTest::reset_test_statistics() {
    finished = false;

    for (unsigned int scale = 0; scale < scales.size(); scale++) {
        memset(test_statistics[scale], 0, sizeof(double) * num_trees * num_replicates[scale]);
    }
}


bool AuTest::is_finished() const {
    return finished;
}

const doubleVector &AuTest::get_p_values() const {
    if (!finished) {
        throw std::runtime_error("AU test: please call calculate_p_values before calling get_p_values");
    }

    return p_values;
}

const doubleVector &AuTest::get_error_values() const {
    if (!finished) {
        throw std::runtime_error("AU test: please call calculate_p_values before calling get_error_values");
    }

    return error_values;
}

double AuTest::p_value(unsigned int tree_num) const {
    assert(tree_num < num_trees);
    return get_p_values().at(tree_num);
}

double AuTest::loglh(unsigned int tree_num) const {
    assert(tree_num < num_trees);
    double tree_loglh = 0;
    for (unsigned int part_id = 0; part_id < msa->part_count(); part_id++) {
        const MSA &part_msa = msa->part_msa(part_id);

        for (size_t s = 0; s < part_msa.num_patterns(); ++s) {
            tree_loglh += persite_loglh[tree_num][part_id][s];
        }
    }
    return tree_loglh;
}

bool AuTest::is_plausible(const unsigned int tree_num) const {
    return p_value(tree_num) > pvalue_cutoff;
}
