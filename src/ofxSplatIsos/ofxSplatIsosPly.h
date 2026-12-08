#pragma once

//#include "logging.h"

#include <vector>
#include <string>
#include <stdexcept>
#include <algorithm>
//#include <llfio.hpp>
#include "ofMain.h" // Include openFrameworks header here if needed

// Helper for reading memory-mapped PLY files with a single element.

namespace ofxSplatIsosPly {
   // namespace llfio = LLFIO_V2_NAMESPACE;

    enum class PlyType {
        Double,
        Float,
        Int,
        UInt,
        Short,
        UShort,
        Char,
        UChar,
    };

    PlyType ply_type_from_string(const std::string& t);

    size_t ply_type_size(PlyType t);

    struct PlyProperty {
        PlyProperty(const std::string& type_,
                    const std::string& name_)
            : type(ply_type_from_string(type_))
            , name(name_) {}

        PlyType type;
        std::string name;
    };

    struct PlyHeader {
        PlyHeader(const std::string& filename);
        size_t header_end_idx;
        size_t num_vertices;
        std::vector<PlyProperty> props;
        size_t row_length;
        std::vector<size_t> offsets;
        char* address; 
        std::shared_ptr<char> storage; // owns the file contents that `address` points into
    };

    template <typename T>
    class PlyAccessor {
    public:
        PlyAccessor(char* buf, size_t row_length, size_t offset)
            : buf_(buf), row_length_(row_length), offset_(offset) {}

        PlyAccessor(char* buf, const PlyHeader& h, size_t prop_idx)
            : PlyAccessor(buf, h.row_length, h.offsets.at(prop_idx)) {}

        T operator()(size_t i) const {
            return *reinterpret_cast<T*>(buf_ + offset_ + i * row_length_);
        }

    private:
        char* buf_;
        size_t row_length_;
        size_t offset_;
    };

    class PlyFile {
    public:
        PlyFile(const std::string& filename)
            
            : header_(filename)
            , ply_body_(reinterpret_cast<char*>(header_.address) + header_.header_end_idx)
            {}

        template <typename T>
        PlyAccessor<T> accessor(const std::string& prop_name) {
            const auto it = std::find_if(header_.props.begin(), header_.props.end(),
                                         [&](const PlyProperty& prop) {
                                             return prop_name == prop.name;
                                         });
            if (it == header_.props.end()) {
                std::string found;
                std::vector<std::pair<std::string, std::string>> groups; // (name without trailing _N, names on one line)
                for (const auto& p : header_.props) {
                    std::string base = p.name;
                    const size_t us = base.find_last_of('_');
                    if (us != std::string::npos && us + 1 < base.size() && base.find_first_not_of("0123456789", us + 1) == std::string::npos) base.resize(us);
                    auto g = std::find_if(groups.begin(), groups.end(), [&](const std::pair<std::string, std::string>& e) { return e.first == base; });
                    if (g == groups.end()) groups.emplace_back(base, p.name);
                    else g->second += " " + p.name;
                }
                for (const auto& g : groups) found += "\n" + g.second;
                throw std::runtime_error("this is not a Gaussian splat PLY: missing property '" + prop_name + "'\nproperties found:" + found);
            }
            const size_t idx = std::distance(header_.props.begin(), it);

            if (sizeof(T) != ply_type_size(header_.props.at(idx).type))
                throw std::runtime_error("property '" + prop_name + "' has an unexpected data type (expected float)");
            return PlyAccessor<T>(ply_body_, header_, idx);
        }

        size_t num_vertices() const { return header_.num_vertices; }

        bool hasProperty(const std::string& prop_name) const {
            for (const auto& p : header_.props) if (p.name == prop_name) return true;
            return false;
        }

    private:
        //llfio::mapped_file_handle file_;
        PlyHeader header_;
        char* ply_body_;
    };
}
