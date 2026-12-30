#include "../cpp/sequence_pack.hpp"
#include <cassert>
#include <cstdio>
#include <string_view>

using namespace sequence_pack;
static std::uint64_t total;
static bool bench;

static void collect(const Block &b) {
    for (std::size_t q = 0; q < b.size(); ++q) {
        const auto &x = b[q];
        if (x.loss) total += x.target;
        if (bench) continue;
        std::printf("%u\t%u\t%u\t%u\t%u\t%u\t", static_cast<unsigned>(x.input),
                    static_cast<unsigned>(x.target), static_cast<unsigned>(x.segment),
                    static_cast<unsigned>(x.position), static_cast<unsigned>(x.attention),
                    static_cast<unsigned>(x.loss));
        for (std::size_t k = 0; k < b.size(); ++k) std::putchar(visible(b, q, k) ? '1' : '0');
        std::putchar('\n');
    }
    assert(!visible(b, b.size(), 0) && !visible(b, 0, SIZE_MAX));
}

template<class E, class F> static void rejects(F f) {
    try { f(); } catch (const E &) { return; }
    throw std::runtime_error("missing exception");
}

static void failures() {
    using Bad = std::invalid_argument;
    rejects<Bad>([]{ Packer p(0, 2, 0, collect); });
    rejects<Bad>([]{ Packer p(65537, 2, 0, collect); });
    rejects<Bad>([]{ Packer p(1, 0, 0, collect); });
    rejects<Bad>([]{ Packer p(1, 65537, 0, collect); });
    rejects<Bad>([]{ Packer p(1, 2, 2, collect); });
    rejects<Bad>([]{ Packer p(1, 2, 0, {}); });
    Packer p(2, 2, 0, [&](const Block &) {
        rejects<std::logic_error>([&]{ p.finish(); });
        throw std::runtime_error("cancel");
    });
    rejects<std::length_error>([&]{ p.push(std::vector<std::uint16_t>(4194305)); });
    rejects<Bad>([&]{ p.push({0, 1, 2}); });
    p.push({0});
    rejects<Bad>([&]{ p.push({0, 1, 2}); });
    rejects<std::runtime_error>([&]{ p.push({0}); });
    rejects<std::logic_error>([&]{ p.finish(); });
    Packer empty(1, 2, 0, collect);
    empty.push({});
    empty.finish();
    rejects<std::logic_error>([&]{ empty.finish(); });
    rejects<std::logic_error>([&]{ empty.push({0}); });
}

int main(int argc, char **argv) {
    bench = argc == 2 && std::string_view(argv[1]) == "--bench";
    if (!bench) failures();
    if (bench) {
        Packer p(1024, 1024, 0, collect);
        std::vector<std::uint16_t> ids(1024);
        for (unsigned i = 0; i < 1024; ++i) ids[i] = static_cast<std::uint16_t>(i);
        for (unsigned i = 0; i < 1024; ++i) p.push(ids);
        p.finish();
        std::printf("%llu\n", static_cast<unsigned long long>(total));
    } else {
        for (std::size_t width = 1; width <= 16; ++width) {
            Packer p(width, 65536, 7, collect);
            for (unsigned d = 0; d < 32; ++d) {
                std::vector<std::uint16_t> ids((d * 13u) % 29u);
                for (std::size_t i = 0; i < ids.size(); ++i)
                    ids[i] = i == 0 ? 7 : i == 1 ? 65535 : static_cast<std::uint16_t>((i + d) % 97);
                p.push(ids);
            }
            p.finish();
        }
    }
    return std::fflush(stdout) ? 1 : 0;
}
