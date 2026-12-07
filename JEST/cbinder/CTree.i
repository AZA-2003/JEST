%module CTree
%{
    #define SWIG_FILE_WITH_INIT
    #include "tree_consensus.h"
    #include "compact_tree.h"
    #include "CTree_utils.h"
    #include "map"
    #include "vector"
    #include "string"
    using namespace std;
    extern vector<string> split_string(string s, char delim);
    extern unordered_map<string, CT_NODE_T> label_to_node(compact_tree tree); 
    extern map<string, vector<string>> label_children(string tree_string, bool is_path);
    
    extern vector<float> get_random_placements_uncertainty (string tree_string, size_t trials, size_t random_placements, size_t num_threads, bool is_path);
    
    extern float get_placement_error(CT_NODE_T u, CT_NODE_T v, compact_tree tree, bool edge_error);
    
    extern map<string,float> get_raw_uncertainty (string jtree, string tree_string, vector<placement_obj>&, size_t num_threads, size_t lwr_idx, size_t en_idx, bool rooted);
    
    extern map<string,float> get_uncertainty_pvalue(string jtree, string tree_string, vector<placement_obj>&, vector<float> random_dist, size_t num_threads, string dest_path, vector<string> fields, bool rooted);
    
    extern vector<string> get_placement_consensus (string jtree, string tree_string, vector<placement_obj>& placements, size_t num_threads, string dest_path, bool get_error, bool edge_Error, vector<string> fields);
    
    extern vector<placement_obj> placement_consensus (string jtree, string tree_string, vector<placement_obj>&, size_t num_threads, string dest_path, bool get_error, bool edge_error, vector<string> fields);
    
    extern vector<vector<string>> get_subgenome_consensus (string jtree, string tree_string, vector<placement_obj>& placements, size_t num_threads, string dest_path, bool get_error, bool edge_error, vector<string> fields, string genome_map, bool multi_copy);
    
    extern subgenome_consensus_obj subgenome_consensus (string jtree, string tree_string, vector<placement_obj>&, size_t num_threads, string dest_path, bool get_error, bool edge_error, vector<string> fields, string genome_map, bool multi_copy);

    extern void placement_error(string jtree, string tree_string, vector<placement_obj>& placements, string reference, size_t num_threads,bool edge_error, string dest_path, vector<string> fields);

   extern map<string, float> placement_stat_subgenome(string jtree, string tree_string, vector<placement_obj>& placements, map<string, string> consensus, size_t num_threads, string dest_path, vector<string> fields, string genome_map, vector<float> random_dist);
 
    extern vector<vector<float>> find_length_pc(string jtree, string tree_string, vector<placement_obj> & placements, vector<string> consensus, size_t num_threads, size_t lwr_idx, size_t en_idx);
    extern vector<vector<float>> find_length_sc(string jtree, string tree_string, vector<placement_obj> & placements, vector<string> consensus, size_t num_threads, size_t lwr_idx, size_t en_idx, string genome_map);

    PyObject* get_placements (const vector<placement_obj> pobj){ 
        size_t nplacements = pobj.size();
        PyObject *list_place = PyList_New(nplacements);
        for (size_t i = 0; i < nplacements; i++){
            PyObject *pl_dict = PyDict_New();
            PyObject *nlist = PyList_New(pobj[i].n.size());
            size_t p_len = pobj[i].p.size();
            PyObject *plist = PyList_New(p_len);
        
            if(nlist && PyList_Check(nlist)){
                PyObject *pname = PyUnicode_FromString(pobj[i].n[0].c_str());
                PyList_SET_ITEM(nlist, 0, pname);
            }
            if(plist && PyList_Check(plist)){
                for(size_t j = 0; j < p_len; j++){
                    PyObject *placement = PyList_New(pobj[i].p[j].size());
                    size_t pfields = pobj[i].p[j].size();
                    for (size_t k = 0; k < pfields; k++){
                        PyObject *py_val = PyFloat_FromDouble(pobj[i].p[j][k]);
                        PyList_SET_ITEM(placement,k,py_val);
                    }
                    PyList_SET_ITEM(plist, j, placement);
                }
            }
            PyDict_SetItemString(pl_dict, "n", nlist);
            Py_DECREF(nlist);
            PyDict_SetItemString(pl_dict, "p", plist);
            Py_DECREF(plist);
            PyList_SET_ITEM(list_place,i,pl_dict);
        }
        return list_place;
    } 

%}

%include <std_string.i>
%include <std_map.i>
%include <std_vector.i>
%include <std_pair.i>
%include <stdint.i>
//%include <stdexcept>
//%include <exception.i>

%template(StrVector) std::vector<std::string>;
%template(FloatVector) std::vector<float>;
%template(DoubleVector) std::vector<double>;
%template(LabelChildrenMap) std::map<std::string, std::vector<std::string>>;
%template(Placement) std::vector<std::vector<float>>;
%template(PlacementUncertainties) std::map<std::string, float>;
%template(ConsensusErrors) std::map<std::string, std::map<std::string, float>>;
%template(PlacementsList) std::vector<placement_obj>;
%template(Consensus) std::map<std::string, std::string>;

%typemap(in) size_t{
    long long temp_val;
    if (!PyLong_Check($input)) {
        PyErr_SetString(PyExc_TypeError, "Expected an integer for size_t");
        SWIG_fail;
    }
    temp_val = PyLong_AsLongLong($input);
    if (temp_val < 0 || (unsigned long long) temp_val > SIZE_MAX){
        PyErr_SetString(PyExc_TypeError, "Out of Bounds, value either too large or is negative");
    }
    $1 = (size_t) temp_val;
}


%typemap (in) std::vector<placement_obj>& (std::vector<placement_obj> temp){
    Py_ssize_t nplacements = PyList_Size($input);
    temp.reserve(nplacements);

    for (Py_ssize_t k = 0; k < nplacements; ++k){
        PyObject *place = PyList_GetItem($input,k);
        
        if (!PyDict_Check(place)) {
            PyErr_SetString(PyExc_TypeError, "List elements must be dictionaries");
            SWIG_fail;
        }

        placement_obj p_obj;

        PyObject *nlist = PyDict_GetItemString(place, "n");
        if (nlist && PyList_Check(nlist)){
            Py_ssize_t nlen = PyList_Size(nlist);
            p_obj.n.reserve(nlen);
            for (Py_ssize_t i = 0; i < nlen; ++i){
                PyObject *item = PyList_GetItem(nlist,i);
                if (PyUnicode_Check(item))    
                    p_obj.n.push_back(PyUnicode_AsUTF8AndSize(item, nullptr));
            }
        }
    
        PyObject *plist = PyDict_GetItemString(place, "p");
        if (plist && PyList_Check(plist)){
            Py_ssize_t plen = PyList_Size(plist);
            p_obj.p.resize(plen);
            for (Py_ssize_t i = 0; i < plen; ++i){
                PyObject *placement = PyList_GetItem(plist, i);
                Py_ssize_t pfields = PyList_Size(placement);
                p_obj.p[i].reserve(pfields);
                for (Py_ssize_t j = 0; j < pfields; ++j) {
                    PyObject *py_val = PyList_GetItem(placement, j);
                    p_obj.p[i].push_back((float)PyFloat_AsDouble(py_val));
                }
            }
        }
        temp.push_back(p_obj);
    }
    $1 = &temp;
}

%typemap (out) std::vector<placement_obj> {
        $result = get_placements($1);
}

%typemap (out) subgenome_consensus_obj {
    subgenome_consensus_obj obj = $1;
    PyObject *pl_dict = PyDict_New();
    PyObject *cplacements = get_placements(obj.jplace);
    PyDict_SetItemString(pl_dict, "jplace", cplacements);
    Py_DECREF(cplacements);
     
    size_t consize = obj.consensus.size();
    PyObject *list_place = PyList_New(consize);
    if(list_place && PyList_Check(list_place)){
        for (size_t i = 0; i < consize; i++){
            size_t c_len = obj.consensus[i].size(); 
            PyObject *clist = PyList_New(c_len);
            for (size_t j = 0; j < c_len; j++){
                    PyObject *pname = PyUnicode_FromString(obj.consensus[i][j].c_str());
                    PyList_SET_ITEM(clist, j, pname);
            }
                PyList_SET_ITEM(list_place, i, clist);
        }      
    }
    else{
        PyErr_SetString(PyExc_TypeError, "Error generating subgenome_consensus object!");
        SWIG_fail;      
    }
    PyDict_SetItemString(pl_dict, "consensus", list_place);
    Py_DECREF(list_place);
    $result = pl_dict;
}

%include "CTree_utils.h"

%newobject label_children;
%newobject get_random_placements;
%newobject get_raw_uncertainty;
%newobject get_uncertainty_pvalue;
%newobject placement_consensus;
%newobject subgenome_consensus;

std::vector<float> get_random_placements_uncertainty (std::string tree_string, size_t trials, size_t random_placements, size_t num_threads, bool is_path);
std::map<std::string, std::vector<std::string>> label_children(std::string tree_string, bool is_path);

std::map<std::string,float> get_raw_uncertainty (std::string jtree, std::string tree_string, std::vector<placement_obj>&, size_t num_threads, size_t lwr_idx, size_t en_idx, bool rooted);

std::map<std::string,float> get_uncertainty_pvalue(std::string jtree, std::string tree_string, std::vector<placement_obj>&, vector<float> random_dist, size_t num_threads, std::string dest_path, std::vector<std::string>, bool rooted);

std::vector<std::string> get_placement_consensus (std::string jtree, std::string tree_string, vector<placement_obj>& placements,  size_t num_threads, std::string dest_path, bool get_error, bool edge_error,std::vector<std::string> fields);

std::vector<placement_obj> placement_consensus (std::string jtree, std::string tree_string, vector<placement_obj>&, size_t num_threads,std::string dest_path, bool get_error, bool edge_error, std::vector<std::string> fields);


std::vector<std::vector<std::string>> get_subgenome_consensus (std::string jtree, std::string tree_string, vector<placement_obj>& placements, size_t num_threads, std::string dest_path, bool get_error, bool edge_error, std::vector<std::string> fields, std::string genome_map, bool multi_copy);

subgenome_consensus_obj subgenome_consensus (std::string jtree, std::string tree_string, vector<placement_obj>& placements, size_t num_threads,std::string dest_path, bool get_error, bool edge_error, std::vector<std::string> fields, std::string genome_map, bool multi_copy);

void placement_error(std::string jtree, std::string tree_string, std::vector<placement_obj>& placements, string reference, size_t num_threads,bool edge_error, std::string dest_path, std::vector<std::string> fields);

std::map<std::string, float> placement_stat_subgenome(std::string jtree, std::string tree_string, std::vector<placement_obj>& placements,std::map<std::string, std::string> consensus, size_t num_threads, std::string dest_path, std::vector<std::string> fields, std::string genome_map, std::vector<float> random_dist);

std::vector<std::vector<float>> find_length_pc(std::string jtree, std::string tree_string, std::vector<placement_obj> & placements, std::vector<string> consensus, size_t num_threads, size_t lwr_idx, size_t en_idx);

std::vector<std::vector<float>> find_length_sc(std::string jtree, std::string tree_string, std::vector<placement_obj> & placements, std::vector<string> consensus, size_t num_threads, size_t lwr_idx, size_t en_idx, std::string genome_map);

// The new typed boundary never passes through placement_obj's float typemap.
%include <exception.i>
%exception {
    try { $action }
    catch (const std::invalid_argument& e) { SWIG_exception(SWIG_ValueError, e.what()); }
    catch (const std::out_of_range& e) { SWIG_exception(SWIG_ValueError, e.what()); }
    catch (const std::exception& e) { SWIG_exception(SWIG_RuntimeError, e.what()); }
}
%template(UInt64Vector) std::vector<unsigned long long>;
// Both batch methods share the immutable index and result conversion below.
%include "tree_consensus.h"
%template(ConsensusResults) std::vector<ConsensusResult>;

%template(TreePoints) std::vector<TreePoint>;

// Preserve generated Python API names used by earlier JEST releases.
%pythoncode %{
FrechetTreeIndex = TreeConsensusIndex
FrechetResult = ConsensusResult
FrechetPoint = TreePoint
FrechetResults = ConsensusResults
FrechetPoints = TreePoints
%}
