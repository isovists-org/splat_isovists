#include "ofxSplatIsosPly.h"
//#include "logging.h"
#include <fstream>
#include <regex>
#include <stdexcept>
#include "ofMain.h" // Include openFrameworks header here if needed

namespace ofxSplatIsosPly {

PlyType ply_type_from_string(const std::string& t) {
    if (t == "double" || t == "float64") return PlyType::Double;
    if (t == "float" || t == "float32") return PlyType::Float;
    if (t == "int" || t == "int32") return PlyType::Int;
    if (t == "uint" || t == "uint32") return PlyType::UInt;
    if (t == "short" || t == "int16") return PlyType::Short;
    if (t == "ushort" || t == "uint16") return PlyType::UShort;
    if (t == "char" || t == "int8") return PlyType::Char;
    if (t == "uchar" || t == "uint8") return PlyType::UChar;
    return PlyType::UChar;
    //LOG_FATAL("invalid type: %s", t.c_str());
}

size_t ply_type_size(PlyType t) {
    switch (t) {
    case PlyType::Double: return sizeof(double);
    case PlyType::Float: return sizeof(float);
    case PlyType::Int:
    case PlyType::UInt: return sizeof(int);
    case PlyType::Short:
    case PlyType::UShort: return sizeof(short);
    case PlyType::Char:
    case PlyType::UChar: return sizeof(char);
    default: ofLogFatalError("PlyHeader") << "should never hapen ";
    }
}

PlyHeader::PlyHeader(const std::string& filename) {
    //// Find header


    //// Extract header
    //const std::string ply_header(file_begin, file_begin+header_end_idx);
    // Open the file
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("cannot open the file");
    }

    // Get the size of the file
    file.seekg(0, std::ios::end);
    size_t file_size = file.tellg();
    file.seekg(0, std::ios::beg);

    // Allocate memory to hold the file contents
    storage.reset(new char[file_size], std::default_delete<char[]>());
    char* file_contents = storage.get();

    // Read the file contents into memory
    file.read(file_contents, file_size);

    // Set the file address
    

    // Convert file_contents to std::string for easier manipulation
    std::string ply_data(file_contents, file_contents + file_size);

    address = file_contents;


    char* const file_begin = reinterpret_cast<char*>(address);
    header_end_idx = [&]() -> size_t {
        size_t z = 0;
        std::string_view END_HEADER_STR = "end_header\n";
        const auto length = file_size;
        for (char* p = file_begin;
            (p = (char*)std::memchr(p, END_HEADER_STR.at(0), file_begin + length - p));
            p++) {
            if (END_HEADER_STR.compare(0, END_HEADER_STR.size(), p, END_HEADER_STR.size()) == 0)
                return p - file_begin + END_HEADER_STR.size();
        }
        return std::string::npos;
    }();
//
//    ofLog(OF_LOG_NOTICE, "address:: " + ofToString(address));
//
//        ofLog(OF_LOG_NOTICE, "end idx: " + ofToString(header_end_idx));
    if (header_end_idx == std::string::npos) {
        throw std::runtime_error("not a valid PLY file (no 'end_header' line found; Windows line endings are not supported)");
    }

    // Extract header
    std::string ply_header = ply_data.substr(0, header_end_idx);

    if (ply_header.rfind("ply\nformat binary_little_endian 1.0", 0) != 0)
        throw std::runtime_error("unsupported PLY format (only 'binary_little_endian 1.0' is supported, not ASCII or big-endian)");

    // Find num vertices
    const std::regex VERTEX_REGEX("element vertex (\\d+)\n");
    auto vtx_matches = std::sregex_iterator(ply_header.begin(), ply_header.end(),
                                            VERTEX_REGEX);
    if (vtx_matches == std::sregex_iterator())
        throw std::runtime_error("PLY header has no 'element vertex N' line");
    num_vertices = std::stoi((*vtx_matches)[1].str());

    // Find properties
    const std::regex PROPERTY_REGEX("property (\\w+) (\\w+)\n");
    const auto prop_match_begin =
        std::sregex_iterator(ply_header.begin(), ply_header.end(), PROPERTY_REGEX);
    props.clear();
    for (auto prop_match = prop_match_begin;
         prop_match != std::sregex_iterator();
         ++prop_match) {
        // const size_t idx = std::distance(prop_match_begin, prop_match);
        const std::string type = (*prop_match)[1].str();
        const std::string name = (*prop_match)[2].str();
        // LOG_INFO("prop %lu: <%s> %s", idx, type.c_str(), name.c_str());
        props.emplace_back(type, name);
    }

    // Find offsets
    row_length = 0;
    offsets.clear();
    for (const PlyProperty& prop : props) {
        offsets.push_back(row_length);
        row_length += ply_type_size(prop.type);
    }

    if (header_end_idx + num_vertices * row_length > file_size)
        throw std::runtime_error("file is truncated or corrupt (header declares " + std::to_string(num_vertices) +
            " vertices of " + std::to_string(row_length) + " bytes, but the file is too short)");
}

}
