#ifndef A7F3C921_5D84_4B6E_9A12_E8C4F07B3D57
#define A7F3C921_5D84_4B6E_9A12_E8C4F07B3D57
/**
 * @brief A shared Similarity Cache that will store dot products for a search and clears the cache once it's over.
 */
class SimilarityCache {
private:
    std::vector<float> dot_products_;
    int num_features_;
    vector<uint> reset_dot_products_;
    const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& data_eigen_;




public:
    SimilarityCache(uint num_features, const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& data):
    num_features_(num_features),
    data_eigen_(data)
    {
        dot_products_.assign(num_features_, 2.0f);
    }

    float get(const Eigen::VectorXf& query, uint item_id){

        if(dot_products_[item_id] == 2.0f){
            dot_products_[item_id] = query.dot(data_eigen_.row(item_id).transpose());    
            reset_dot_products_.push_back(item_id);
        }
        return dot_products_[item_id];
    }


    void reset(){
        for(const uint& id : reset_dot_products_){
            dot_products_[id] = 2.0f;
        }
        reset_dot_products_.clear();
    }

    size_t size() const {
        return reset_dot_products_.size();
    }
    

};

/**
 * @brief A rebindable reference to a SimilarityCache.
 *
 * Allows switching between local and shared similarity caches
 * without changing the HNSW implementation.
 */
class SimilarityCacheRef {
private:
    SimilarityCache* cache_;
    vector<uint>& local_to_global_;

public:
    SimilarityCacheRef(SimilarityCache& cache, vector<uint>& local_to_global_)
        : 
        cache_(&cache),
        local_to_global_(local_to_global_)
        {}

    void rebind(SimilarityCache& cache) {
        cache_ = &cache;
    }

    float get(const Eigen::VectorXf& query, uint item_id) {
        return cache_->get(query, local_to_global_[item_id]);
    }
    float getGlobal(const Eigen::VectorXf& query, uint item_id) {
        return cache_->get(query, item_id);
    }

    void reset() {
        cache_->reset();
    }
};

#endif //A7F3C921_5D84_4B6E_9A12_E8C4F07B3D57