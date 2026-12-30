#ifndef SEQUENCE_PACK_HPP
#define SEQUENCE_PACK_HPP

#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sequence_pack {

struct Slot {
    std::uint16_t input, target;
    std::uint32_t segment, position;
    bool attention, loss;
};
using Block = std::vector<Slot>;

inline bool visible(const Block &b, std::size_t q, std::size_t k) noexcept {
    return k <= q && q < b.size() && b[q].attention && b[k].attention &&
           b[q].segment != 0 && b[q].segment == b[k].segment;
}

// The sink receives a borrowed block. Copy it to retain it. Throw to cancel.
class Packer {
    std::size_t width_;
    std::uint32_t vocab_;
    std::uint16_t pad_;
    std::function<void(const Block &)> sink_;
    Block block_;
    bool ready_ = true;

    void check() const {
        if (!ready_) throw std::logic_error("packer inactive or in callback");
    }
    void emit() {
        ready_ = false;  // Remain stopped if the sink throws.
        sink_(block_);
        block_.clear();
        ready_ = true;
    }

public:
    Packer(std::size_t width, std::uint32_t vocab, std::uint32_t pad,
           std::function<void(const Block &)> sink)
        : width_(width), vocab_(vocab), pad_(static_cast<std::uint16_t>(pad)),
          sink_(std::move(sink)) {
        if (!width || width > 65536 || !vocab || vocab > 65536 || pad >= vocab || !sink_)
            throw std::invalid_argument("invalid packing configuration");
        block_.reserve(width);
    }
    Packer(const Packer &) = delete;
    Packer &operator=(const Packer &) = delete;

    // One complete document. Validate it before changing the partial block.
    void push(const std::vector<std::uint16_t> &ids) {
        check();
        if (ids.size() > 4194304) throw std::length_error("document too large");
        for (auto id : ids)
            if (id >= vocab_) throw std::invalid_argument("unknown token ID");

        std::uint32_t segment = block_.empty() ? 1 : block_.back().segment + 1;
        std::uint32_t position = 0;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const bool more = i + 1 < ids.size();
            block_.push_back({ids[i], more ? ids[i + 1] : pad_, segment, position++, true, more});
            if (block_.size() == width_) {
                emit();
                segment = 1;
                position = 0;
            }
        }
    }

    void finish() {
        check();
        if (!block_.empty()) {
            block_.resize(width_, Slot{pad_, pad_, 0, 0, false, false});
            emit();
        }
        ready_ = false;
    }
};

}  // namespace sequence_pack
#endif
