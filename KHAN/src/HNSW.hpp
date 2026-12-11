#ifndef A7F3C921_5D84_4B6E_9A12_E8C4F07B3D56
#define A7F3C921_5D84_4B6E_9A12_E8C4F07B3D56
#include "ProgressBar.hpp"
/**
 * @brief Hierarchical Navigable Small World implementation.
 * 
 * Uses an angular range based stopping conditions and a hierarchical graph structure to perform approximate nearest neighbor search.
 */
// UPDATE: Add a structure where we can directly test as soon as a dot product is taken and it satisfies our threshold its added to the items to be returned




struct ClosestCompare {
    const vector<float>* dot_products;

    bool operator()(uint a, uint b) const {
        return (*dot_products)[a] < (*dot_products)[b];
    }
};

struct FarthestCompare {
    const vector<float>* dot_products;

    bool operator()(uint a, uint b) const {
        return (*dot_products)[a] > (*dot_products)[b];
    }
};

// Heaps for getting closest and furthest neighbors
template <typename T, typename Container, typename Compare>
class Heap : public std::priority_queue<T, Container, Compare> {
public:
    using std::priority_queue<T, Container, Compare>::priority_queue;

    Container& get_container() {
        return this->c;
    }
    const Container& get_container() const {
        return this->c;
    }

    Container extract_container() {
        return std::move(this->c);
    }
};

using ClosestHeap = Heap<uint, vector<uint>, ClosestCompare>;
using FarthestHeap = Heap<uint, vector<uint>, FarthestCompare>;




class HNSW{
private:
    struct Node{
        uint max_layer;
        vector<vector<uint>> neighbors;
    };
    const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& data_eigen_;


public:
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
    vector<float> dot_products_;
    vector<uint> reset_dot_products_;
    vector<bool> visited_;
    vector<uint> reset_visited_;
    std::mt19937 rng_;
    std::uniform_real_distribution<double> dist_;
    vector<Node> hnsw_graph_;

    HNSW( const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& data, uint num_features, double num_degrees = 10, uint M = 16, uint efConstruction = 200, uint ef = 50, double mL = 0.0 , uint ep = 0, int debug = 0):
        data_eigen_(data),
        dimension_(data.cols()),
        num_degrees_(num_degrees),
        num_features_(num_features),
        debug_(debug),
        M_(M),
        M_max_(M ),
        M0_max_(M * 2),
        efConstruction_(efConstruction),
        ef_(ef),
        mL_(mL > 0.0 ? mL : 1.0 / std::log(M)),
        rng_(42),
        dist_(0.0, 1.0),
        ep_(ep),
        max_layer_(0),
        extendCandidates_(false),
        keepPrunedConnections_(false)
    {
        
        hnsw_graph_.resize(num_features_);
        // UPDATE: Dot Products will come from a different place and not be local to each graph.
        dot_products_.assign(num_features_, 2.0f);
        visited_.assign(num_features_, false);

        // Insert the points sequentially and build the hnsw_graph_
        ProgressBar progress(num_features_);

        for (uint i = 0; i < num_features_; ++i) {
            insert(i);
            progress.update(i + 1);
        }

        std::cout << "\nHNSW indexing complete.\n";


    }

    void update_graph(uint item_id, vector<uint> &selected_neighbors, uint layer){
        Node &x = hnsw_graph_[item_id];
        x.neighbors[layer] = selected_neighbors;
        uint max_neighbors = (layer == 0) ? M0_max_ : M_max_;
        for (const uint& neighbor : selected_neighbors) {

            hnsw_graph_[neighbor].neighbors[layer].push_back(item_id);
            if(hnsw_graph_[neighbor].neighbors[layer].size() > max_neighbors){
                Eigen::VectorXf query = data_eigen_.row(neighbor).transpose();
                hnsw_graph_[neighbor].neighbors[layer] = select_neighbors_uncached( query, hnsw_graph_[neighbor].neighbors[layer], max_neighbors );
            }
        }
        
        
    }


    // UPDATE: The current implementation adds all the points in the dataset to the graph id wise but ideally it should be added one vector at a time. I am willing to let it be as it is right now.
    /**
     * @brief Inserts a point in the HNSW graph.
     * @param item_id The ID of the item to insert.
     */
    void insert(uint item_id){
        double x = std::max(dist_(rng_), std::numeric_limits<double>::min());
        Eigen::VectorXf query = data_eigen_.row(item_id).transpose();
        hnsw_graph_[item_id].max_layer = static_cast<uint>(-std::log(x) * mL_);
        

        hnsw_graph_[item_id].neighbors.resize(hnsw_graph_[item_id].max_layer + 1);

        // First node: initialize the entry point and return
        if (item_id == 0) {
            ep_ = item_id;
            max_layer_ = hnsw_graph_[item_id].max_layer;
            return;
        }

        // auto cmp = [&](uint a, uint b) {
        //     return dot_products_[a] < dot_products_[b];
        // };
        // std::priority_queue<uint, vector<uint>, decltype(cmp)> W(cmp);
        ClosestHeap W(ClosestCompare{&dot_products_});
        // vector<uint> W_vec;
        vector<uint> ep = {ep_};
        // Finding Entry Points till the layer in which the item appears is reached.
        for(uint layer = max_layer_; layer > hnsw_graph_[item_id].max_layer; --layer){
            // Search for neighbors in the current layer
            W = search_layer_closest(query, ep, 1, layer);
            // Get closest point to query item_id.
            ep = {get_closest_point(W)};

            // W = decltype(W)(cmp, std::move(W_vec));

            
        }
        for(int layer = std::min(max_layer_, hnsw_graph_[item_id].max_layer); layer >=0; --layer){
            W = search_layer_closest(query, ep, efConstruction_, layer);
            // Select M closest neighbors from W
            // vector<uint> W_vec = W.extract_container();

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

        //reset the dot products for the next search
        for(const uint& id : reset_dot_products_){
            dot_products_[id] = 2.0f;
        }
        reset_dot_products_.clear();


        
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
            if(dot_products_[candidate_id] == 2.0f){
                dot_products_[candidate_id] = query.dot(data_eigen_.row(candidate_id).transpose());    
                reset_dot_products_.push_back(candidate_id);
            } 
            float similarity = dot_products_[candidate_id];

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
        uint worst_index = 0;

        for (size_t i = 0; i < W.size(); ++i) {
            uint candidate_id = W[i];
            if(dot_products_[candidate_id] == 2.0f){
                dot_products_[candidate_id] = query.dot(data_eigen_.row(candidate_id).transpose()); 
                reset_dot_products_.push_back(candidate_id);
            } 
            float similarity = dot_products_[candidate_id];

            if (similarity < worst_similarity) {
                worst_similarity = similarity;
                worst_item_id = candidate_id;
                worst_index = i;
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
                            // UPDATE: Abstracting this monstrosity is top priority now 
                            if(dot_products_[neighbor] == 2.0f){
                                dot_products_[neighbor] = query.dot(data_eigen_.row(neighbor).transpose()); 
                                reset_dot_products_.push_back(neighbor);
                            }
                            W.push(neighbor);
                            W_set.insert(neighbor);
                        }
                    }
                }
                        
            }
        }
        ClosestHeap W_d(ClosestCompare{&dot_products_});
        vector<uint> selected_neighbors;

        while(!W.empty() && selected_neighbors.size() < M){
            
            // Find the closest point to the query in W
            uint closest_point = get_closest_point(W);
            float similarity_W = dot_products_[closest_point];
            bool add_to_selected = true;
            for(const uint& selected : selected_neighbors){
                // useless dot products unique to hnsw (Question : can it happen that these cause us to become worse than bruteforce? maybe count all dot products taken ? )
                float similarity_selected_neighbors = data_eigen_.row(closest_point).dot(data_eigen_.row(selected));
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
                float sim = query.dot(data_eigen_.row(W[i]).transpose());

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
                    data_eigen_.row(closest_point).dot(
                        data_eigen_.row(selected)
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
                float sim = query.dot(data_eigen_.row(W_d[i]).transpose());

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

        // vector<uint> Found_Neighbors;
        // vector<uint> Candidates;
        // Turned Found_Neighbors and Candidates into Heaps for O(1) access to correspoding furthest and closest elements.

        // auto min_cmp = [&](uint a, uint b) {
        //     return dot_products_[a] < dot_products_[b];
        // };
        // auto max_cmp = [&](uint a, uint b) {
        //     return dot_products_[a] > dot_products_[b];
        // };
        // std::priority_queue<uint, vector<uint>, decltype(max_cmp)> Found_Neighbors(max_cmp);
        // std::priority_queue<uint, vector<uint>, decltype(min_cmp)> Candidates(min_cmp);

        FarthestHeap Found_Neighbors(FarthestCompare{&dot_products_});
        ClosestHeap Candidates(ClosestCompare{&dot_products_});

        for( uint enter_point : ep){

            if(dot_products_[enter_point] == 2.0f){
                dot_products_[enter_point] = query.dot(data_eigen_.row(enter_point).transpose()); 
                reset_dot_products_.push_back(enter_point);
            }
            if(!visited_[enter_point]){
                visited_[enter_point] = true;
                reset_visited_.push_back(enter_point);

                Found_Neighbors.push(enter_point);
                Candidates.push(enter_point);
            }
            

        }
        

        while(!Candidates.empty()){
            //UPDATE: This will create unnecessary delays, use a min-heap to get the closest candidate and the farthest neighbor in O(log n) time instead of O(n) time.
            uint closest_candidate = get_closest_point(Candidates);
            uint farthest_neighbor = get_farthest_point(Found_Neighbors);
            if(dot_products_[closest_candidate] < dot_products_[farthest_neighbor]){
                break;
            }
            const Node& closest_candidate_node = hnsw_graph_[closest_candidate];
            if(layer <= closest_candidate_node.max_layer){ //What is this line? is this just like a sanity check?
                
                for(const uint& neighbor : closest_candidate_node.neighbors[layer]){

                    if(!visited_[neighbor]){
                        visited_[neighbor] = true;
                        reset_visited_.push_back(neighbor);
                        farthest_neighbor = get_farthest_point(Found_Neighbors);


                        // UPDATE: This part really comes up a lot would be really nice to abstract it into a class that does this
                        if(dot_products_[neighbor] == 2.0f){
                            dot_products_[neighbor] = query.dot(data_eigen_.row(neighbor).transpose()); 
                            reset_dot_products_.push_back(neighbor);
                        }
                        if(dot_products_[neighbor] > dot_products_[farthest_neighbor] || Found_Neighbors.size() < ef){
                            Candidates.push(neighbor);
                            Found_Neighbors.push(neighbor);
                            if(Found_Neighbors.size() > ef){
                                uint worst_neighbor = get_farthest_point(Found_Neighbors);
                                // UPDATE: This loop really shows why this should be a max-heap
                                // Remove the worst neighbor from Found_Neighbors
                                // for (size_t i = 0; i < Found_Neighbors.size(); ++i) {
                                //     if (Found_Neighbors[i] == worst_neighbor) {
                                //         Found_Neighbors[i] = Found_Neighbors.back();
                                //         Found_Neighbors.pop_back();
                                //         break;
                                //     }
                                // }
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
        return ClosestHeap( ClosestCompare{&dot_products_}, W.extract_container() );
    }


  




    vector<uint> search(const Eigen::VectorXf& query, uint K, uint ef){
        // vector<uint> Found_Neighbors;
        ClosestHeap Found_Neighbors(ClosestCompare{&dot_products_});
        vector<uint> ep = {ep_};
        for(uint layer = max_layer_; layer > 0; --layer){
            Found_Neighbors = search_layer_closest(query, ep, 1, layer);
            ep = {get_closest_point(Found_Neighbors)};
        }
        Found_Neighbors = search_layer_closest(query, ep, ef, 0);
        // std::sort( Found_Neighbors.begin(), Found_Neighbors.end(),
        //     [&](uint a, uint b){
        //         return dot_products_[a] > dot_products_[b];
        //     }
        // );

        // // Keep the K closest neighbors
        // if(Found_Neighbors.size() > K){
        //     Found_Neighbors.resize(K);
        // }

        vector<uint> results;

        while(!Found_Neighbors.empty() && results.size() < K){
            results.push_back(get_closest_point(Found_Neighbors));
        }
        //Reset the dot products for the next search
        for(const uint& id : reset_dot_products_){
            dot_products_[id] = 2.0f;
        }
        reset_dot_products_.clear();
        return results;
    }



};


#endif // A7F3C921_5D84_4B6E_9A12_E8C4F07B3D56