#ifndef B91E6D42_8A37_4F10_A5C2_73D9E6B81420
#define B91E6D42_8A37_4F10_A5C2_73D9E6B81420
#include "ProgressBar.hpp"
#include "SimilarityCache.hpp"
#include "headers.hpp"
/**
 * @brief Hierarchical Navigable Small World implementation.
 * 
 * Uses an angular range based stopping conditions and a hierarchical graph structure to perform approximate nearest neighbor search.
 */
// UPDATE: Add a structure where we can directly test as soon as a dot product is taken and it satisfies our threshold its added to the items to be returned


class HNSW{
private:
    struct Node{
        uint max_layer;
        vector<vector<uint>> neighbors;
    };
    const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& data_eigen_;


public:
    unordered_map<uint, uint> global_to_local_;
    vector<uint> local_to_global_;
    SimilarityCacheRef dot_products_;
    uint dimension_;
    double num_degrees_;
    uint num_features_;
    uint debug_;
    uint M_;
    uint M_max_;
    uint M0_max_;
    uint efConstruction_;
    uint ef_;
    double mL_;
    uint ep_;
    uint max_layer_;
    bool extendCandidates_;
    bool keepPrunedConnections_;
    vector<bool> visited_;
    vector<uint> reset_visited_;
    std::mt19937 rng_;
    std::uniform_real_distribution<double> dist_;
    vector<Node> hnsw_graph_;
    vector<unordered_set<uint>> union_graph_;
    vector<std::mutex> union_mutexes_;

    HNSW( const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& data, uint num_features, SimilarityCache &cache, double num_degrees = 10, uint M = 16, uint efConstruction = 200, uint ef = 50, double mL = 0.0 , uint ep = 0, int debug = 0):
        data_eigen_(data),
        dot_products_(cache, local_to_global_),
        dimension_(data.cols()),
        num_degrees_(num_degrees),
        num_features_(0),
        debug_(debug),
        M_(M),
        M_max_(M ),
        M0_max_(M * 2),
        efConstruction_(efConstruction),
        ef_(ef),
        mL_(mL > 0.0 ? mL : 1.0 / std::log(M)),
        ep_(ep),
        max_layer_(0),
        extendCandidates_(false),
        keepPrunedConnections_(false),
        rng_(42),
        dist_(0.0, 1.0)
    {}

    void update_graph(uint item_id, vector<uint> &selected_neighbors, uint layer){
        Node &x = hnsw_graph_[item_id];
        x.neighbors[layer] = selected_neighbors;
        uint max_neighbors = (layer == 0) ? M0_max_ : M_max_;
        for (const uint& neighbor : selected_neighbors) {

            hnsw_graph_[neighbor].neighbors[layer].push_back(item_id);
            if(hnsw_graph_[neighbor].neighbors[layer].size() > max_neighbors){
                Eigen::VectorXf query = data_eigen_.row(local_to_global_[neighbor]).transpose();
                hnsw_graph_[neighbor].neighbors[layer] = select_neighbors_uncached_optimized( query, hnsw_graph_[neighbor].neighbors[layer], max_neighbors );
            }
        }
        
        
    }


    // UPDATE: The current implementation adds all the points in the dataset to the graph id wise but ideally it should be added one vector at a time. I am willing to let it be as it is right now.
    /**
     * @brief Inserts a point in the HNSW graph.
     * @param item_id The global item_ID of the item to insert.
     */
    void insert(uint global_item_id){
        double x = std::max(dist_(rng_), std::numeric_limits<double>::min());
        Eigen::VectorXf query = data_eigen_.row(global_item_id).transpose();
        // Global ID to local ID mapping.
        hnsw_graph_.emplace_back();
        visited_.push_back(false);
        uint item_id = local_to_global_.size();
        local_to_global_.push_back(global_item_id);
        global_to_local_[global_item_id] = item_id;
        
        hnsw_graph_[item_id].max_layer = static_cast<uint>(-std::log(x) * mL_);
        

        hnsw_graph_[item_id].neighbors.resize(hnsw_graph_[item_id].max_layer + 1);

        // First node: initialize the entry point and return
        if (item_id == 0) {
            ep_ = item_id;
            max_layer_ = hnsw_graph_[item_id].max_layer;
            num_features_++;
            return;
        }



        ClosestHeap W(ClosestCompare{&dot_products_, &query});

        vector<uint> ep = {ep_};
        // Finding Entry Points till the layer in which the item appears is reached.
        for(uint layer = max_layer_; layer > hnsw_graph_[item_id].max_layer; --layer){
            // Search for neighbors in the current layer
            W = search_layer_closest(query, ep, 1, layer);
            // Get closest point to query item_id.
            ep = {get_closest_point(W)};
            
        }
        for(int layer = std::min(max_layer_, hnsw_graph_[item_id].max_layer); layer >=0; --layer){
            W = search_layer_closest(query, ep, efConstruction_, layer);
            // Select M closest neighbors from W

            vector<uint> selected_neighbors = select_neighbors(query, W, M_, layer);
            // Update the graph with the new neighbors
            update_graph(item_id, selected_neighbors, layer);
            if(layer > 0 && !W.empty()){

                ep = W.get_container(); 
            }
        }

 
        if(hnsw_graph_[item_id].max_layer > max_layer_){
            max_layer_ = hnsw_graph_[item_id].max_layer;
            ep_ = item_id;
        }
        num_features_++;
        //reset the dot products for the next search
        dot_products_.reset();


        
    }


    /**
     * @brief Gives the closest point's item_id from the query item_id from the list of candidates W and deletes it from W.
     * @param query The query vector.
     * @param W The list of candidate points.
     * @return The item_id of the closest point.
     */
    uint get_closest_point(const Eigen::VectorXf& query,  vector<uint>& W) {
        float best_similarity = -1.0f;
        uint best_item_id = 0;
        uint best_index = 0;

        for (size_t i = 0; i < W.size(); ++i) {
            uint candidate_id = W[i];
            float similarity = dot_products_.get(query, candidate_id);

            if (similarity > best_similarity) {
                best_similarity = similarity;
                best_item_id = candidate_id;
                best_index = i;
            }
        }
        // Remove the selected point from W
        W[best_index] = W.back();
        W.pop_back();
        return best_item_id;
    }

    /**
     * @brief Gives the farthest point's item_id from the query item_id from the list of candidates W.
     * @param query The query vector.
     * @param W The list of candidate points.
     * @return The item_id of the farthest point.
     */
    uint get_farthest_point(const Eigen::VectorXf& query,  vector<uint>& W) {
        float worst_similarity = 1.0f;
        uint worst_item_id = 0;


        for (size_t i = 0; i < W.size(); ++i) {
            uint candidate_id = W[i];
            float similarity = dot_products_.get(query, candidate_id);


            if (similarity < worst_similarity) {
                worst_similarity = similarity;
                worst_item_id = candidate_id;

            }
        }
        return worst_item_id;
    }


    /**
    * @brief Gives the farthest point's item_id from the max heap.
    * @param W The max heap of candidate points.
    * @return The item_id of the farthest point.
    */
    template <typename Heap>
    uint get_farthest_point(Heap& W) {
        return W.top();
    }

    /**
    * @brief Gives the closest point's item_id from the min heap and deletes it.
    * @param W The min heap of candidate points.
    * @return The item_id of the closest point.
    */
    template <typename Heap>
    uint get_closest_point(Heap& W) {
        uint closest = W.top();
        W.pop();
        return closest;
    }

    /**
     * @brief Selects neighbors based on the heuristic technique described in the HNSW paper. Basically minimize the distance between the neighbors and the query point while maximizing the distance between the neighbors themselves.
     * @param query The query vector.
     * @param C The list of candidate points.
     * @param M The maximum number of neighbors to select.
     * @param layer The layer in which the neighbors are being selected.
     * @param extendCandidates Whether to extend the candidate list with neighbors of the candidates.
     * @param keepPrunedConnections Whether to keep pruned connections in the graph.

     * @return M elements selected from C based on the heuristic technique.
     */
     vector<uint> select_neighbors(const Eigen::VectorXf& query, const ClosestHeap& C, uint M, uint layer, bool extendCandidates = false, bool keepPrunedConnections = false){
        ClosestHeap W = C;
        const vector<uint>& C_vec = C.get_container();
        unordered_set<uint> W_set(C_vec.begin(), C_vec.end());
        
        if(extendCandidates){
            // Extend the candidate list with neighbors of the candidates
            for(const uint& candidate : C_vec){
                const Node& candidate_node = hnsw_graph_[candidate];
                if(layer <= candidate_node.max_layer){ //Again is this just a sanity check?
                    
                    for(const uint& neighbor : candidate_node.neighbors[layer]){
                        if(W_set.find(neighbor) == W_set.end()){
                            dot_products_.get(query, neighbor);
                            W.push(neighbor);
                            W_set.insert(neighbor);
                        }
                    }
                }
                        
            }
        }

        ClosestHeap W_d(ClosestCompare{&dot_products_, &query});
        vector<uint> selected_neighbors;

        while(!W.empty() && selected_neighbors.size() < M){
            
            // Find the closest point to the query in W
            uint closest_point = get_closest_point(W);

            float similarity_W = dot_products_.get(query, closest_point);

            bool add_to_selected = true;
            for(const uint& selected : selected_neighbors){
                // useless dot products unique to hnsw (Question : can it happen that these cause us to become worse than bruteforce? maybe count all dot products taken ? This can be cached if we think about it but is it worth paying O(N^2) in terms of memory ?)
                float similarity_selected_neighbors = data_eigen_.row(local_to_global_[closest_point]).dot(data_eigen_.row(local_to_global_[selected]));
                if(similarity_selected_neighbors > similarity_W){
                    add_to_selected = false;
                    break;
                }
            }
            if(add_to_selected){
                selected_neighbors.push_back(closest_point);
            }
            else{
                W_d.push(closest_point);
            }
        }
        if(keepPrunedConnections){
            // Add some of the pruned connections to the selected neighbors
            while(selected_neighbors.size() < M && !W_d.empty()){
                uint closest_point = get_closest_point(W_d);
                selected_neighbors.push_back(closest_point);
            }
        }
        return selected_neighbors;
    }

    /**
     * @brief Does not cache dot products and selects neighbors based on the heuristic technique described in the HNSW paper. Basically minimize the distance between the neighbors and the query point while maximizing the distance between the neighbors themselves.
     * @param query The query vector.
     * @param C The list of candidate points.
     * @param M The maximum number of neighbors to select.

     * @return M elements selected from C based on the heuristic technique.
     */
    vector<uint> select_neighbors_uncached( const Eigen::VectorXf& query, const vector<uint>& C, uint M ) {
        vector<uint> W = C;
        vector<uint> W_d;
        vector<uint> selected_neighbors;

        while (!W.empty() && selected_neighbors.size() < M) {

            // Find the candidate closest to query (highest cosine similarity).
            uint best_index = 0;
            float best_similarity = -std::numeric_limits<float>::infinity();

            for (uint i = 0; i < W.size(); ++i) {
                float sim = query.dot(data_eigen_.row(local_to_global_[ W[i] ]).transpose());

                if (sim > best_similarity) {
                    best_similarity = sim;
                    best_index = i;
                }
            }

            uint closest_point = W[best_index];
            W[best_index] = W.back();
            W.pop_back();

            bool add_to_selected = true;

            for (const uint& selected : selected_neighbors) {
                float similarity_selected =
                    data_eigen_.row(local_to_global_[closest_point]).dot(
                        data_eigen_.row(local_to_global_[selected])
                    );

                if (similarity_selected > best_similarity) {
                    add_to_selected = false;
                    break;
                }
            }

            if (add_to_selected) {
                selected_neighbors.push_back(closest_point);
            } else {
                W_d.push_back(closest_point);
            }
        }

        // Preserve the keepPrunedConnections behavior.
        while (selected_neighbors.size() < M && !W_d.empty()) {
            uint best_index = 0;
            float best_similarity = -std::numeric_limits<float>::infinity();

            for (uint i = 0; i < W_d.size(); ++i) {
                float sim = query.dot(data_eigen_.row( local_to_global_[W_d[i]] ).transpose());

                if (sim > best_similarity) {
                    best_similarity = sim;
                    best_index = i;
                }
            }

            selected_neighbors.push_back(W_d[best_index]);
            W_d[best_index] = W_d.back();
            W_d.pop_back();
        }

        return selected_neighbors;
    }

    /**
     * @brief Search a layer of the HNSW graph for neighbors of a query point.
     * @param query The query vector.
     * @param ep The item_id of the entry point for the search.
     * @param ef The number of candidates to consider during the search.
     * @param layer The layer in which the neighbors are being selected.

     * @return Elements that are closest to the query point according to the similarity threshold.
     */

     FarthestHeap search_layer(const Eigen::VectorXf& query, const vector<uint> &ep, uint ef, uint layer){
        // UPDATE: If we go about a paralelized approach we need a visited_ vector for each mini HNSW or better yet for each mask, however if it is a serialized approach you only need one for the entire Index. 

        FarthestHeap Found_Neighbors(FarthestCompare{&dot_products_, &query});
        ClosestHeap Candidates(ClosestCompare{&dot_products_, &query});
        for( uint enter_point : ep){


            dot_products_.get(query, enter_point);
            if(!visited_[enter_point]){
                visited_[enter_point] = true;
                reset_visited_.push_back(enter_point);

                Found_Neighbors.push(enter_point);
                Candidates.push(enter_point);
            }
            

        }
        

        while(!Candidates.empty()){

            uint closest_candidate = get_closest_point(Candidates);
            uint farthest_neighbor = get_farthest_point(Found_Neighbors);

            if(dot_products_.get(query, closest_candidate) < dot_products_.get(query, farthest_neighbor)){
                break;
            }
            const Node& closest_candidate_node = hnsw_graph_[closest_candidate];
            if(layer <= closest_candidate_node.max_layer){ //What is this line? is this just like a sanity check?
                
                for(const uint& neighbor : closest_candidate_node.neighbors[layer]){

                    if(!visited_[neighbor]){
                        visited_[neighbor] = true;
                        reset_visited_.push_back(neighbor);
                        farthest_neighbor = get_farthest_point(Found_Neighbors);

                        if(dot_products_.get(query, neighbor) > dot_products_.get(query, farthest_neighbor) || Found_Neighbors.size() < ef){
                            Candidates.push(neighbor);
                            Found_Neighbors.push(neighbor);
                            if(Found_Neighbors.size() > ef){
                                // uint worst_neighbor = get_farthest_point(Found_Neighbors);
                                Found_Neighbors.pop();
                            }
                        }
                    }
                }
            }
        }
        //UPDATE: This visited business be abstracted into a single function.
        for(const uint& id : reset_visited_){
            visited_[id] = false;
        }
        reset_visited_.clear();
        

        

        return Found_Neighbors;
    }


    //Wrapper functions
    FarthestHeap search_layer_farthest(const Eigen::VectorXf& query, const vector<uint>& ep, uint ef, uint layer){
        return search_layer(query, ep, ef, layer);
    }

    ClosestHeap search_layer_closest(const Eigen::VectorXf& query, const vector<uint>& ep, uint ef, uint layer){
        FarthestHeap W = search_layer(query, ep, ef, layer);

        return ClosestHeap( ClosestCompare{&dot_products_, &query}, W.extract_container() );
    }


  


    /**
     * @brief Search the HNSW graph for its K nearest neighbors.
     * @param query The query vector.
     * @param K The number of points to search.
     * @param ef The number of candidates to consider during the search.
     * @return K Nearest Elements that are closest to the query point according to the similarity threshold.
     */

    vector<uint> search(const Eigen::VectorXf& query, uint K, uint ef){

        ClosestHeap Found_Neighbors(ClosestCompare{&dot_products_, &query});
        vector<uint> ep = {ep_};
        for(uint layer = max_layer_; layer > 0; --layer){
            Found_Neighbors = search_layer_closest(query, ep, 1, layer);
            ep = {get_closest_point(Found_Neighbors)};
        }
        Found_Neighbors = search_layer_closest(query, ep, ef, 0);

        vector<uint> results;

        while(!Found_Neighbors.empty() && results.size() < K){
            results.push_back(local_to_global_[get_closest_point(Found_Neighbors)]);
        }

        dot_products_.reset();
        return results;
    }


    /**
     * @brief Sets up the multi HNSW coordinated search by traversing first greedily to the layer 0.
     * @param query The query vector.
     * @param state GraphSearchState stores the search state of a graph in the coordinated multi HNSW search, it stores the local_neighbors of the graph and the greedy_neighbors and a reference to the global_neighbors.
     * @param rho The similarity threshold we wish to probe for.
     * @return State is updated so local_neighbors, greedy_neighbors and global_neighbors are initialized to the entry point for layer 0.
     */
    void setup_search(const Eigen::VectorXf& query, GraphSearchState &state, float rho){

        ClosestHeap Found_Neighbors(ClosestCompare{&dot_products_, &query});
        vector<uint> ep = {ep_};
        for(uint layer = max_layer_; layer > 0; --layer){
            Found_Neighbors = search_layer_closest(query, ep, 1, layer);
            ep = {get_closest_point(Found_Neighbors)};
        }
        uint point = ep.front();
        state.candidates.push(point);
        state.local_neighbors.push(point);
        state.greedy_neighbors.push(point);
        if( (!state.global_seen[local_to_global_[point]] && dot_products_.get(query, point) >= rho )|| state.global_neighbors.empty()) {
            state.global_neighbors.push(local_to_global_[point]);
            state.global_seen[local_to_global_[point]] = true;
            state.global_seen_reset.push_back(local_to_global_[point]);
        }

        visited_[point] = true;
        reset_visited_.push_back(point);

    }

    /**
     * @brief Rebind the Similarity Cache to a different Cache. (Used to have parallelized construction with temporary caches and then swapped for global shared cache after)
     * @param cache The SimilarityCache.
     * @return Graph's SimilarityCache is now pointing to new cache.
     */
    void rebind_cache(SimilarityCache& cache) {
        dot_products_.rebind(cache);
    }

    /**
     * @brief Maintain a greedy_neighbors heap in the state. It stores g fraction of the closest local_neighbors, this is inline with Lucene's implementation of coordinated multi HNSW search. 
     * @param state GraphSearchState it has local_neighbors and greedy_neighbors that this function utilizes.
     * @param g Fraction of local_neighbors that greedy_neighbors contains.
     * @param point Local item_id of the new point added to local_neighbors that is used to update greedy_neighbors.
     * @return greedy_neighbors updated.
     */
    void update_heap(GraphSearchState &state, float g, uint point, const Eigen::VectorXf& query){
        uint capacity = ceil(g * state.local_neighbors.size());
        if(state.greedy_neighbors.size() < capacity) state.greedy_neighbors.push(point);
        else if(dot_products_.get(query, point) > dot_products_.get(query, state.greedy_neighbors.top())){
            state.greedy_neighbors.pop();
            state.greedy_neighbors.push(point);
        }
    }

    /**
     * @brief One Serach Step in a HNSW graph in a coordinated search of multiple HNSW graphs for points that lie inside a similarity Threshold of Rho. Techniques of HSJ Ths are used in the search step to adapt Standard HNSW from KNN to a threshold based similarity search.
     * @param query The query vector.
     * @param graph_queue Queue of GraphSearchStates stores the search states of a graph in the coordinated multi HNSW search, it stores the local_neighbors of the graph and the greedy_neighbors and a reference to the global_neighbors.
     * @param rho The similarity threshold we are probing for.
     * @param g Fraction of local_neighbors that greedy_neighbors contains.
     * @return One search step is performed for the graph in the Lucene's coordinated multi HNSW search.
     */


    //  UPDATE: get rid of passing global neighbors
    void search_step(const Eigen::VectorXf& query, queue<GraphSearchState> &graph_queue, FarthestHeap &global_neighbors, float rho, float g){
        GraphSearchState state = std::move(graph_queue.front());
        graph_queue.pop();
        if(state.candidates.empty()){
            for(auto x : reset_visited_) visited_[x] = false;
            reset_visited_.clear();
            return;
        } 

        uint closest_candidate = get_closest_point(state.candidates);
        uint farthest_neighbor = get_farthest_point(state.local_neighbors);

        float farthest_neighbor_sim = dot_products_.get(query, farthest_neighbor), closest_candidate_sim = dot_products_.get(query, closest_candidate);
        bool cannot_improve = closest_candidate_sim < farthest_neighbor_sim, outside_range = farthest_neighbor_sim < rho;



        if(cannot_improve && outside_range ) {
            for(auto x : reset_visited_) visited_[x] = false;
            reset_visited_.clear();
            return;
        }
        
        const Node& closest_candidate_node = hnsw_graph_[closest_candidate];

                
        for(const uint& neighbor : closest_candidate_node.neighbors[0]){

            if(!visited_[neighbor]){
                visited_[neighbor] = true;
                reset_visited_.push_back(neighbor);
                farthest_neighbor = get_farthest_point(state.local_neighbors);
                uint greedy_farthest_neighbor = state.greedy_neighbors.top();
                uint global_farthest_neighbor = state.global_neighbors.top();

                // UPDATE: Abstract this to a function
                float neighbor_sim = dot_products_.get(query, neighbor);
                float farthest_neighbor_sim = dot_products_.get(query, farthest_neighbor);
                float greedy_farthest_sim = dot_products_.get(query, greedy_farthest_neighbor);
                float global_farthest_sim = dot_products_.getGlobal(query, global_farthest_neighbor);

                bool improves_local = neighbor_sim > farthest_neighbor_sim;
                bool improves_greedy = neighbor_sim > greedy_farthest_sim;
                bool improves_global = neighbor_sim > global_farthest_sim;
                // bool within_range = neighbor_sim >= rho;
                bool local_has_space = state.local_neighbors.size() < state.ef;

                bool competitive = improves_local &&
                (improves_greedy || improves_global);

                // bool admit = competitive || local_has_space || within_range;
                bool admit = competitive || local_has_space;


                if(admit){
                    state.candidates.push(neighbor);
                    state.local_neighbors.push(neighbor);
                    
                    if(dot_products_.get(query, neighbor) > dot_products_.getGlobal(query, global_farthest_neighbor) || dot_products_.get(query, neighbor) >= rho)
                        if(!state.global_seen[local_to_global_[neighbor]]){
                            state.global_neighbors.push(local_to_global_[neighbor]);
                            state.global_seen[local_to_global_[neighbor]] = true;
                            state.global_seen_reset.push_back(local_to_global_[neighbor]);
                        }
                    
                    if(state.local_neighbors.size() > state.ef  ){
                        // uint worst_neighbor = get_farthest_point(Found_Neighbors);
                        farthest_neighbor = get_farthest_point(state.local_neighbors);
                        if(dot_products_.get(query, farthest_neighbor) < rho)
                        state.local_neighbors.pop();
                    }

                    if (state.global_neighbors.size() > state.ef) {
                        uint worst = get_farthest_point(state.global_neighbors);

                        if (dot_products_.getGlobal(query, worst) < rho){
                            state.global_neighbors.pop();
                            // state.global_seen[worst] = false;
                        }
                    }
                    update_heap(state, g, neighbor, query);

                }
            }
        }
        
        graph_queue.push(std::move(state));



    }


    /**
     * @brief Range Search according to HSJ Ths for HNSW adapted to Range search instead of KNN.
     * @param query The query vector.
     * @param ep The item_id of the entry point for the search.
     * @param ef The number of candidates to consider during the search.
     * @param layer The layer in which the neighbors are being selected.
     * @param rho The similarity threshold we are probing for.
     * @return One search step is performed for the graph in the Lucene's coordinated multi HNSW search.
     */
     FarthestHeap search_range_layer(const Eigen::VectorXf& query, const vector<uint> &ep, uint ef, uint layer, float rho){
        // UPDATE: If we go about a paralelized approach we need a visited_ vector for each mini HNSW or better yet for each mask, however if it is a serialized approach you only need one for the entire Index. 

        FarthestHeap Found_Neighbors(FarthestCompare{&dot_products_, &query});
        ClosestHeap Candidates(ClosestCompare{&dot_products_, &query});
        for( uint enter_point : ep){


            dot_products_.get(query, enter_point);
            if(!visited_[enter_point]){
                visited_[enter_point] = true;
                reset_visited_.push_back(enter_point);

                Found_Neighbors.push(enter_point);
                Candidates.push(enter_point);
            }
            

        }
        

        while(!Candidates.empty()){

            uint closest_candidate = get_closest_point(Candidates);
            uint farthest_neighbor = get_farthest_point(Found_Neighbors);

            if(dot_products_.get(query, closest_candidate) < dot_products_.get(query, farthest_neighbor) && dot_products_.get(query, farthest_neighbor) < rho){
                break;
            }
            const Node& closest_candidate_node = hnsw_graph_[closest_candidate];
            if(layer <= closest_candidate_node.max_layer){ //What is this line? is this just like a sanity check?
                
                for(const uint& neighbor : closest_candidate_node.neighbors[layer]){

                    if(!visited_[neighbor]){
                        visited_[neighbor] = true;
                        reset_visited_.push_back(neighbor);
                        farthest_neighbor = get_farthest_point(Found_Neighbors);

                        if(dot_products_.get(query, neighbor) > dot_products_.get(query, farthest_neighbor) || Found_Neighbors.size() < ef || dot_products_.get(query, neighbor) >= rho){
                            Candidates.push(neighbor);
                            Found_Neighbors.push(neighbor);
                            if(Found_Neighbors.size() > ef  ){
                                // uint worst_neighbor = get_farthest_point(Found_Neighbors);
                                farthest_neighbor = get_farthest_point(Found_Neighbors);
                               
                                if(dot_products_.get(query, farthest_neighbor) < rho)
                                Found_Neighbors.pop();
                            }
                        }
                    }
                }
            }
        }
        //UPDATE: This visited business be abstracted into a single function.
        for(const uint& id : reset_visited_){
            visited_[id] = false;
        }
        reset_visited_.clear();

        while (!Found_Neighbors.empty() && dot_products_.get(query, Found_Neighbors.top()) < rho)
        {
            Found_Neighbors.pop();
        }
        

        

        return Found_Neighbors;
    }

    

   /**
     * @brief Explore one node from the Global Candidate heap. It uses the HSJ Ths Variant of HNSW for Range Retrieval.
     * @param local_id The local id of the mini HNSW graph.
     * @param query The query vector.
     * @param farthest_sim The farthest similarity of the point in the global Found_Neighbors.
     * @param sim The similarity of the point being explored.
     * @param rho The similarity threshold we are probing for.
     * @param Candidates The Global Candidate Heap.
     * @param Found_Neighbors The global Found_Neighbors.
     * @param ef The ef search parameter.
     * @param global_seen The points already explored till now.
     * @param global_seen_reset The points already seen in exploration for resetting the global_seen vector.
     * @return Complete exporation of the node.
     */
    void expand_node(uint local_id, const Eigen::VectorXf& query, float farthest_sim, float sim, float rho, GlobalCandidateHeap& Candidates, FarthestHeap& Found_Neighbors, uint ef, std::vector<bool>* global_seen, std::vector<uint>* global_seen_reset){
        if(sim < farthest_sim && sim < rho){
            return;
        }
        const Node& closest_candidate_node = hnsw_graph_[local_id];
        uint layer = 0;
        if(layer <= closest_candidate_node.max_layer){ //What is this line? is this just like a sanity check?
                
            for(const uint& neighbor : closest_candidate_node.neighbors[layer]){

                if(!visited_[neighbor]){
                    visited_[neighbor] = true;
                    reset_visited_.push_back(neighbor);
                    // farthest_neighbor = get_farthest_point(Found_Neighbors);

                    if(dot_products_.get(query, neighbor) > farthest_sim || Found_Neighbors.size() < ef || dot_products_.get(query, neighbor) >= rho){

                        GlobalSearchState state;
                        state.local_id = neighbor;
                        state.global_id = local_to_global_[neighbor];
                        state.graph = this;
                        state.similarity = dot_products_.get(query, neighbor);
                        state.global_seen = global_seen;
                        state.global_seen_reset = global_seen_reset;
                        
                        Candidates.push(state);

                        if (!(*state.global_seen)[state.global_id]) {
                            Found_Neighbors.push(state.global_id);
                            (*state.global_seen)[state.global_id] = true;
                            state.global_seen_reset->push_back(local_to_global_[neighbor]);
                        }


                        if(Found_Neighbors.size() > ef  ){
                            if(farthest_sim< rho)
                                Found_Neighbors.pop();
                        }
                    }
                }
            }
        }
    }
    

   /**
     * @brief Initialize search of the graph for Global Beam Search. The top layer traversals are performed for each mini Graph. (Each Graph is searched independently, a search state is a pair of {point, graph}, the same point may be searched independently across different graphs.)
     * @param query The query vector.
     * @param state Global Search state contains the local_id, graph pointer, global_id, similarity and pointers for global_seen and global_seen_reset.
     * @param rho The similarity threshold we are probing for.
     * @param Found_Neighbors The global Found_Neighbors.
     * @return Initialize Search for Global Beam Search of {point, graph} pair.
     */
    void initialize_search(const Eigen::VectorXf& query, GlobalSearchState &state, float rho, FarthestHeap& Found_Neighbors){

        ClosestHeap Candidates(ClosestCompare{&dot_products_, &query});
        vector<uint> ep = {ep_};
        for(uint layer = max_layer_; layer > 0; --layer){
            Candidates = search_layer_closest(query, ep, 1, layer);
            ep = {get_closest_point(Candidates)};
        }
        uint point = ep.front();


        state.local_id = point;
        state.global_id = local_to_global_[point];
        state.graph = this;
        state.similarity = dot_products_.get(query, point);

        // UPDATE: Add Global Seen to this.
        if ((!(*state.global_seen)[state.global_id] && state.similarity >= rho) || Found_Neighbors.empty()) {
            Found_Neighbors.push(local_to_global_[point]);
            (*state.global_seen)[local_to_global_[point]] = true;
            state.global_seen_reset->push_back(local_to_global_[point]);
        }

        visited_[point] = true;
        reset_visited_.push_back(point);

    }

     /**
     * @brief Reset the visited vector of the graph.
     * @return visited vector of graph is reset.
     */
    void reset_visited(){
        for(const uint& id : reset_visited_){
            visited_[id] = false;
        }
        reset_visited_.clear();
    }

   /**
     * @brief Initialize search of the graph for Global Beam Search. The top layer traversals are performed for each mini Graph. The top layer traversal is used to obtain the enter points for the global search layer.
     * @param query The query vector.
     * @param state Global Search state contains the local_id, graph pointer, global_id, similarity and pointers for global_seen and global_seen_reset.
     * @param rho The similarity threshold we are probing for.
     * @param Found_Neighbors The global Found_Neighbors.
     * @param enter_points The enter_points for the global search layer.
     * @return Initialize enter_points for Global Beam Search.
     */
    void initialize_search(const Eigen::VectorXf& query, GlobalSearchState &state, float rho, FarthestHeap& Found_Neighbors, vector<uint> &enter_points){

        ClosestHeap Candidates(ClosestCompare{&dot_products_, &query});
        vector<uint> ep = {state.ep};
        
        if(hnsw_graph_[ep.front()].max_layer == 1 && hnsw_graph_[ep.front()].neighbors[1].empty()){
            uint global_id = local_to_global_[state.ep];

            if(!(*state.global_seen)[global_id]){
                (*state.global_seen)[global_id] = true;
                state.global_seen_reset->push_back(global_id);
                enter_points.push_back(global_id);
            }
            return;
        }

        for(uint layer = hnsw_graph_[ep.front()].max_layer; layer > 0; --layer){

            Candidates = search_layer_closest(query, ep, 1, layer);
            ep = {get_closest_point(Candidates)};
        }
        uint point = ep.front();
        uint global_id = local_to_global_[point];
        if(!(*state.global_seen)[global_id]){
            (*state.global_seen)[global_id] = true;
            state.global_seen_reset->push_back(global_id);
            enter_points.push_back(global_id);
            // float similarity = dot_products_.get(query, point);

            // if(Found_Neighbors.empty() || similarity > rho) Found_Neighbors.push(global_id);
        }
        

    }
    
    
    
   /**
     * @brief Initialize the global search layer.
     * @param num_features The number of points in the global layer.
     * @return Initialize  Global Search Layer.
     */    
    void initialize_global_layer(uint num_features) {
        hnsw_graph_.resize(num_features);
        union_graph_.resize(num_features);
        visited_.assign(num_features, false);
        local_to_global_.resize(num_features);
        std::iota(local_to_global_.begin(), local_to_global_.end(), 0);
        for (auto& node : hnsw_graph_) {
            node.max_layer = 0;
            node.neighbors.resize(1);
        }
        union_mutexes_ = vector<std::mutex>(num_features);

    }
    /**
     * @brief Insert point in Global Layer and have its union of neighbors across LSH Buckets be connected in global layer and select the M best neighbors to connect in global layer across to HNSW Heuristic.
     * @param item_id The item_id of the global layer.
     * @param neighbors The neighbors of the point across the mini Graphs of all its LSH Buckets.
     * @return Insert point in global layer and connect it to its neighbors.
     */  
    void build_global_layer(uint item_id, unordered_set<uint> &neighbors){
        Node &x = hnsw_graph_[item_id];
        uint layer = 0;
        vector<uint> v(neighbors.begin(), neighbors.end());
        Eigen::VectorXf query = data_eigen_.row(item_id).transpose();
        // ClosestHeap candidates(
        //     ClosestCompare{&dot_products_, &query},
        //     std::move(v)
        // );
        
        x.neighbors[layer] = select_neighbors_uncached_optimized(query, v, M0_max_);

        // dot_products_.reset();
    }

    
    /**
     * @brief Get a set of neighbors of a point in the mini Graph.
     * @return Neighbors of a point in the mini Graph. 
     */  
    unordered_set<uint> get_neighbors(uint global_id){
        uint local_id = global_to_local_[global_id];
        uint layer = 0;
        vector<uint> v = hnsw_graph_[local_id].neighbors[layer];
        for(uint &x : v){
            x = local_to_global_[x];
        }
        unordered_set<uint> neighbors;
        for (uint x : v) {
            neighbors.insert(x);
        }
        return neighbors;
    }
    
    /**
     * @brief Add the mini graph of the bucket to its mask graph. Layer 0 is not included in the mask graph since it is added to the global layer. 
     * @param mini_graph Pointer to the LSH bucket's mini graph. 
     * @return Top layers of bucket graph added into mask graph as disconnected graph segment.
     */  
    void add(HNSW* mini_graph) {
        uint mini_num_nodes = mini_graph->local_to_global_.size();
        vector<uint> mini_to_mask(mini_num_nodes, UINT_MAX);

        // Assign new local IDs to nodes with upper layers.
        for (uint i = 0; i < mini_num_nodes; i++) {
            Node &x = mini_graph->hnsw_graph_[i];

            if (x.max_layer == 0)
                continue;

            uint global_id = mini_graph->local_to_global_[i];
            uint local_id = local_to_global_.size();

            mini_to_mask[i] = local_id;
            local_to_global_.push_back(global_id);
            visited_.push_back(false);
            global_to_local_[global_id] = local_id;
            hnsw_graph_.emplace_back();
        }

        // Move nodes and translate upper-layer neighbors.
        for (uint i = 0; i < mini_num_nodes; i++) {
            if (mini_to_mask[i] == UINT_MAX)
                continue;

            Node &x = mini_graph->hnsw_graph_[i];

            for (uint layer = 1; layer <= x.max_layer; layer++) {
                for (uint &neighbor : x.neighbors[layer]) {
                    neighbor = mini_to_mask[neighbor];
                }
            }

            hnsw_graph_[mini_to_mask[i]] = std::move(x);
        }
    }


    /**
     * @brief Get a union of all edges of layer 0 in a LSH bucket in the global layer
     * @param mini_graph Pointer to the LSH bucket's mini graph. 
     * @return Layer 0 of bucket graph unioned into global layer.
     */  
    void unify(HNSW* mini_graph){
        #pragma omp parallel for
        for(uint i = 0; i < mini_graph->local_to_global_.size(); i++ ){
            uint layer = 0;
            uint global_id = mini_graph->local_to_global_[i];
            Node &x = mini_graph->hnsw_graph_[i];

            union_mutexes_[global_id].lock();

            for(uint j = 0; j < x.neighbors[layer].size(); j++  ){
                uint local_id = x.neighbors[layer][j];
                uint neighbor = mini_graph->local_to_global_[local_id];

                union_graph_[global_id].insert(neighbor);
            }
            union_mutexes_[global_id].unlock();

            x.neighbors[layer].clear();
            
        }
    }


    void initialize_mask_graph() {
        hnsw_graph_.clear();
        visited_.clear();
        local_to_global_.clear();
        global_to_local_.clear();

        ep_ = 0;
        max_layer_ = 0;
        num_features_ = 0;
    }

    void promote() {
        if (hnsw_graph_.empty())
            return;

        std::uniform_int_distribution<uint> dist(0, hnsw_graph_.size() - 1);
        uint point_id = dist(rng_);

        Node& node = hnsw_graph_[point_id];
        node.max_layer = 1;
        node.neighbors.resize(2);

        max_layer_ = 1;
        ep_ = point_id;
    }


    vector<uint> select_neighbors_uncached_optimized(
        const Eigen::VectorXf& query,
        const vector<uint>& C,
        uint M
    ) {
        if (C.empty() || M == 0)
            return {};

        // Calculate query similarities exactly once.
        vector<pair<float, uint>> candidates;
        candidates.reserve(C.size());

        for (uint id : C) {
            uint global_id = local_to_global_[id];

            float sim = query.dot(
                data_eigen_.row(global_id).transpose()
            );

            candidates.emplace_back(sim, id);
        }

        // Highest query similarity first.
        sort(candidates.begin(), candidates.end(),
            [](const auto& a, const auto& b) {
                return a.first > b.first;
            }
        );

        vector<uint> selected;
        vector<uint> discarded;

        selected.reserve(M);

        // HNSW diversity heuristic.
        for (const auto& [query_sim, candidate] : candidates) {

            if (selected.size() >= M)
                break;

            bool good = true;

            uint candidate_global = local_to_global_[candidate];

            for (uint chosen : selected) {

                uint chosen_global = local_to_global_[chosen];

                float similarity = data_eigen_.row(candidate_global).dot(
                    data_eigen_.row(chosen_global)
                );

                if (similarity > query_sim) {
                    good = false;
                    break;
                }
            }

            if (good)
                selected.push_back(candidate);
            else
                discarded.push_back(candidate);
        }

        // Keep pruned connections.
        for (uint id : discarded) {
            if (selected.size() >= M)
                break;

            selected.push_back(id);
        }

        return selected;
    }


};

// Constructor for GraphSearchState
inline GraphSearchState::GraphSearchState(
    HNSW* graph,
    FarthestHeap& global_neighbors,
    vector<bool>& global_seen,
    const Eigen::VectorXf& query,
    uint ef,
    uint max_ef,
    vector<uint>& global_seen_reset
)
    : graph(graph),
      candidates(ClosestCompare{&graph->dot_products_, &query}),
      local_neighbors(FarthestCompare{&graph->dot_products_, &query}),
      greedy_neighbors(FarthestCompare{&graph->dot_products_, &query}),
      global_neighbors(global_neighbors),
      global_seen(global_seen),
      global_seen_reset(global_seen_reset),
      ef(ef),
      max_ef(max_ef)
{}


#endif // B91E6D42_8A37_4F10_A5C2_73D9E6B81420