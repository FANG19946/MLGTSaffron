#ifndef A7F3C921_5D84_4B6E_9A12_E8C4F07B3D56
#define A7F3C921_5D84_4B6E_9A12_E8C4F07B3D56



#include "headers.hpp"
#include <algorithm>
#include <execution>
#include <fstream>
#include <stdexcept>
#include <parallel/algorithm>
#include "ProgressBar.hpp"
#include <atomic>
#include <tuple>
#include "MaskMatrix.hpp"
#include "HNSW.hpp"
#include "SimilarityCache.hpp"

namespace hydra_hsnw{
    struct MiniGraph{
        std::unique_ptr<HNSW> graph;

    };

    struct HashNode
    {
        unordered_map<uint, MiniGraph> postings;
        
    };





/**
 * @brief A True Inverted Index that will store hashes and the global ids of the items that set them as follows
 * 
 * Hash Function range is 0 to R
 * We have L such hash functions
 * The inverted index will store an array of size num_masks_ which will have the mask_id and a pointer to a HNSW graph
 * The hashmap key = hash_function + h_val * num_hashes_
 * How to access the elements: hash_buckets_[pool_id].postings[key] will return a MiniGraph which 
 * contains the pointer to the HNSW Graph
 * 
 */
class MultiHNSWIndex {
public:
    vector<HashNode> hash_buckets_; 
    uint num_hashes_;
    uint threshold_;
    uint num_masks_;
    uint num_shards_;
    uint mask_size_;
    uint num_features_;
    vector<uint8_t> visited_;
    SimilarityCache cache_;
    vector<uint> global_ids_;
    SimilarityCacheRef global_cache_ref_;
    const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& data_eigen_;
    vector<bool> global_seen;
    vector<uint> global_seen_reset_;
    float g_;
    HNSW global_layer_;

    
    /**
     * @brief Construct a new MultiHNSWIndex with specified parameters.
     * @param num_masks_ The number of pools.
     * @param num_hashes The number of hashes (LSH functions) per item.
     * @param threshold The number of matching hashes required for a query match.
     */
    MultiHNSWIndex(const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& data, uint num_features, uint num_masks, uint num_hashes, uint threshold, float g = 0.2) 
        : 
        num_hashes_(num_hashes),
        threshold_(threshold),
        num_masks_(num_masks),
        // num_shards_(32),
        num_features_(num_features),
        visited_(num_features_, 0),
        cache_(num_features, data),
        global_ids_(num_features),
        global_cache_ref_(cache_, global_ids_),
        data_eigen_(data),
        g_(g), 
        global_layer_(data, 0, cache_, 10, 8, 100, 50, 0.0, 0, 0)
        
    {
        std::iota(global_ids_.begin(), global_ids_.end(), 0);
        hash_buckets_.resize(num_masks_);
        global_seen.resize(num_features);
        
    }

    /**
     * @brief Generates Key for the Hashmap
     *  
     * @param hash_index The id of Hash Function
     * @param h_val The hash value
     */
    
    inline uint getPoolHashKey(uint hash_index, bool h_val) const {
       uint x = 0;
        if(h_val){
            x = 1;
       }
        uint key = hash_index + x * num_hashes_;
        return key;
    }


    

    /**
     * @brief Builds the inverted index of mini HNSW graphs from given item binary hashes and masks.
     *  
     * @param all_hashes A 2D vector where all_hashes[i] contains the binary hashes for item i.
     * @param sky_map A MaskMatrix which contains all the masks for the KHAN. 
     */
    void build(const vector<vector<bool>>& all_hashes, const MaskMatrix &sky_map ){

        hash_buckets_.clear();
        hash_buckets_.resize(num_masks_);



        uint num_features = all_hashes.size();
        mask_size_ = sky_map.mask_size_;

        
        // Generate Mask Hashes
        vector<vector<uint>> mask_hashes;
        mask_hashes.resize(num_masks_, vector<uint>(num_features));

        ProgressBar progress(num_masks_);
        std::atomic<uint64_t> completed_masks{0};
        cout<<"Generating Compressed Hashes "<<endl;
        #pragma omp parallel for collapse(2) schedule(static)
        for(uint mask_id = 0; mask_id < num_masks_; mask_id++){
            for(uint item_id = 0; item_id < num_features; item_id++){
                mask_hashes[mask_id][item_id] = sky_map.getCompressedHash(all_hashes[item_id], sky_map.masks_[mask_id]);
                if(item_id == num_features - 1)
                {
                    uint64_t done = completed_masks.fetch_add(1) + 1;
                    progress.update(done);
                }
            }
            
        }

        struct Entry {
            uint32_t key;
            uint32_t item_id;
        };


        completed_masks = 0;
        cout << "Building Inverted Index for Each Mask" << endl;
        // UPDATE: Create local caches once per loop and then use them instead of creating one cache per iteration
        #pragma omp parallel for
        for (uint mask_id = 0; mask_id < num_masks_; mask_id++) {
            
            std:: vector<Entry> entries;
            // double expected = static_cast<double>(num_features) / (1ull << sky_map.mask_size_);



            entries.reserve(num_features);
            for(uint item_id = 0; item_id < num_features; item_id++){
                
                Entry x;
                uint key = mask_hashes[mask_id][item_id];
                x.key = key;
                x.item_id = item_id;
                entries.push_back(x);

            }

            // sort entries by key
            __gnu_parallel::sort( entries.begin(), entries.end(),
                [](const Entry& a, const Entry& b) {
                    return a.key < b.key;
                });
                
            // Create a local cache for this bucket
            SimilarityCache local_cache(num_features, data_eigen_);

            for(int i = (int)entries.size() - 1 ; i >= 0; ){
                uint key = entries[i].key;    

                MiniGraph mini_hnsw;
                mini_hnsw.graph = std::make_unique<HNSW>(
                    data_eigen_,
                    0,          // Initially empty
                    local_cache,
                    10,         // num_degrees
                    8,          // M
                    100,        // efConstruction
                    50,         // ef
                    0.0,        // mL (automatic)
                    0,          // ep
                    0           // debug
                );

                mini_hnsw.graph->insert(entries[i].item_id);
                i--;
                while(i >= 0 && key == entries[i].key){

                    mini_hnsw.graph->insert(entries[i].item_id);
                    i--;
                    
                }
                // Switch to shared cache
                // local_cache.reset();
                mini_hnsw.graph->rebind_cache(cache_);
            


                hash_buckets_[mask_id].postings[key] = std::move(mini_hnsw);

            }
            uint64_t done = completed_masks.fetch_add(1) + 1;
            progress.update(done);
                                
        }

        ProgressBar global_progress(num_features_);
        std::atomic<uint64_t> completed{0};
        // build global layer
        cout<<"Building Global Layer"<<endl;
        global_layer_.initialize_global_layer(num_features);
        #pragma omp parallel for schedule(dynamic, 32)
        for(uint item_id = 0; item_id <  num_features_; item_id++){
            unordered_set<uint> neighbors;
            for(uint mask_id = 0; mask_id < sky_map.num_masks_; mask_id++){
                uint hash = sky_map.getCompressedHash(all_hashes[item_id], sky_map.masks_[mask_id]);
                HNSW* graph = hash_buckets_[mask_id].postings.at(hash).graph.get();
                unordered_set<uint> s = graph->get_neighbors(item_id);
                neighbors.insert(s.begin(), s.end());

            }
            #pragma omp critical(global_layer_build)
            {
                global_layer_.build_global_layer(item_id, neighbors);
            }
            uint64_t done = completed.fetch_add(1) + 1;
            global_progress.update(done);
        }
        cout<<"Global Layer Built."<<endl;
        
    }

   /**
     * @brief Query Binary Hash is masked using the different masks of MaskMatrix sky_map to get compressed hashes for each
     * mask, the Inverted Index for that mask is then queried with the compressed hash value and the candidate neighbor 
     * item_ids are returned.
     *
     * @param query_hash vector<bool> The pre-computed binary hashes of the query vector.
     * @param sky_map MaskMatrix that holds all the binary masks.
     * @return set<uint> That contains item_ids of the possible candidate items.
     */

    std::tuple<vector<uint>, double, double, double, double> get_matches(const vector<bool> &query_hash, const MaskMatrix &sky_map, const Eigen::VectorXf& query, double theta, uint ef = 30, uint t = 1 ){
        
        vector<uint> compressed_hashes;
        FarthestHeap Found_Neighbors(
            FarthestCompare{
                &global_cache_ref_,
                &query
            }
        );
        // GlobalCandidateHeap Candidates;
        // uint tr = t * num_masks_;


        float rho = std::cos(theta * M_PI / 180.0f);

        // std::queue<HNSW*> graph_queue;
        vector<uint> enter_points;


        compressed_hashes = sky_map.getCompressedHash(query_hash);

        auto setup_start = std::chrono::steady_clock::now();
        // Search setup
        for( uint mask_id = 0; mask_id < sky_map.num_masks_; mask_id++ ){


            uint key = compressed_hashes[mask_id];

            auto it = hash_buckets_[mask_id].postings.find(key);
            if(it == hash_buckets_[mask_id].postings.end()){
                continue;
            }

            GlobalSearchState state;
            state.global_seen = &global_seen;
            state.global_seen_reset = &global_seen_reset_;

            state.graph = it->second.graph.get();
            // graph_queue.push(state.graph);

            state.graph->initialize_search(query, state, rho, Found_Neighbors, enter_points);
            // Candidates.push(state);
            



            // GraphSearchState state(
            //     it->second.graph.get(),
            //     global_neighbors,
            //     global_seen,
            //     query,
            //     ef,
            //     max_ef,
            //     global_seen_reset_
            // );

            // state.graph->setup_search(query, state, rho);
            // graph_queue.push(std::move(state));

            
            // UPDATE: This function is not complete yet. Need to Add HNSW doubling beam logic, Share interpoint dot products, maybe create a small LRU Cache? Lucenes Multi Graph Search.


            

        }

        auto setup_end = std::chrono::steady_clock::now();

        double setup_search_time =
            std::chrono::duration<double, std::milli>(
                setup_end - setup_start
            ).count();
        
        auto coordinated_search_start = std::chrono::steady_clock::now();



        
        // Coordinated Search
        // while(!graph_queue.empty()){
        //     graph_queue.front().graph->search_step(query, graph_queue, global_neighbors, rho, g_);
        // }
        // while(!Candidates.empty()){
        //     GlobalSearchState state = Candidates.top();
        //     Candidates.pop();
        //     // float farthest_sim = cache_.get(query, Found_Neighbors.top());
        //     float farthest_sim = Found_Neighbors.empty() ? -1.0f : cache_.get(query, Found_Neighbors.top());
        //     state.graph->expand_node(state.local_id, query, farthest_sim, state.similarity, rho, Candidates, Found_Neighbors, tr, state.global_seen, state.global_seen_reset);
        // }
        Found_Neighbors = global_layer_.search_range_layer(query, enter_points, ef, 0, rho);




        auto coordinated_search_end = std::chrono::steady_clock::now();

        double coordinated_search_time =
            std::chrono::duration<double, std::milli>(
                coordinated_search_end - coordinated_search_start
            ).count();

        
        auto final_filter_start = std::chrono::steady_clock::now();
        //Final Filter 
        // while(!Found_Neighbors.empty()){
        //     if(cache_.get(query, Found_Neighbors.top()) < rho) Found_Neighbors.pop();
        //     else break;
        // }
        auto final_filter_end = std::chrono::steady_clock::now();
        double final_filter_time =
            std::chrono::duration<double, std::milli>(
                final_filter_end - final_filter_start
            ).count();

        auto reset_start = std::chrono::steady_clock::now();
        // resets
        for(uint &x : global_seen_reset_) global_seen[x] = false;
        global_seen_reset_.clear();
        auto result = Found_Neighbors.get_container();

        cache_.reset();
        // while (!graph_queue.empty()){
        //     graph_queue.front()->reset_visited();
        //     graph_queue.pop();
        // }
        
        auto reset_end = std::chrono::steady_clock::now();

        double reset_time =
            std::chrono::duration<double, std::milli>(
                reset_end - reset_start
            ).count();

        return {
            result,
            setup_search_time,
            coordinated_search_time,
            final_filter_time,
            reset_time
        };    


    }
    

};
}


#endif /* A7F3C921_5D84_4B6E_9A12_E8C4F07B3D56 */
