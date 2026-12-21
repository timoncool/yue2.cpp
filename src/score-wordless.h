// score-wordless.h: a planned section no lyric line is sung in keeps its
// chords and its instrument, while the vocal voice rests through it.
//
// The planner writes notes into the Vocal voice of an intro, an outro or a
// section the lyrics leave empty; with no syllable to carry them they are sung
// as a wordless "aaah". Sections are matched to the lyrics' [tag] blocks in
// order and by kind, as the lyric schedule matches them.
#pragma once

#include <algorithm>
#include <cstring>
#include <iterator>
#include <string>
#include <vector>

struct Yue2LyricBlock {
    std::string kind;
    bool        sung = false;
};

static bool yue2_wordless_alpha(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

static bool yue2_wordless_digit(unsigned char c) {
    return c >= '0' && c <= '9';
}

static bool yue2_wordless_separator(unsigned code, bool english_keywords) {
    // Inclusive non-ASCII ranges generated from Unicode categories P, S, Z, Cc, Cf
    // plus text/emoji presentation selectors U+FE0E and U+FE0F.
    struct Range {
        unsigned first, last;
    };
    static constexpr Range separators[] = {
        { 0x80, 0xa9 }, { 0xab, 0xb1 }, { 0xb4, 0xb4 }, { 0xb6, 0xb8 },
        { 0xbb, 0xbb }, { 0xbf, 0xbf }, { 0xd7, 0xd7 }, { 0xf7, 0xf7 },
        { 0x2c2, 0x2c5 }, { 0x2d2, 0x2df }, { 0x2e5, 0x2eb }, { 0x2ed, 0x2ed },
        { 0x2ef, 0x2ff }, { 0x375, 0x375 }, { 0x37e, 0x37e }, { 0x384, 0x385 },
        { 0x387, 0x387 }, { 0x3f6, 0x3f6 }, { 0x482, 0x482 }, { 0x55a, 0x55f },
        { 0x589, 0x58a }, { 0x58d, 0x58f }, { 0x5be, 0x5be }, { 0x5c0, 0x5c0 },
        { 0x5c3, 0x5c3 }, { 0x5c6, 0x5c6 }, { 0x5f3, 0x5f4 }, { 0x600, 0x60f },
        { 0x61b, 0x61f }, { 0x66a, 0x66d }, { 0x6d4, 0x6d4 }, { 0x6dd, 0x6de },
        { 0x6e9, 0x6e9 }, { 0x6fd, 0x6fe }, { 0x700, 0x70d }, { 0x70f, 0x70f },
        { 0x7f6, 0x7f9 }, { 0x7fe, 0x7ff }, { 0x830, 0x83e }, { 0x85e, 0x85e },
        { 0x888, 0x888 }, { 0x890, 0x891 }, { 0x8e2, 0x8e2 }, { 0x964, 0x965 },
        { 0x970, 0x970 }, { 0x9f2, 0x9f3 }, { 0x9fa, 0x9fb }, { 0x9fd, 0x9fd },
        { 0xa76, 0xa76 }, { 0xaf0, 0xaf1 }, { 0xb70, 0xb70 }, { 0xbf3, 0xbfa },
        { 0xc77, 0xc77 }, { 0xc7f, 0xc7f }, { 0xc84, 0xc84 }, { 0xd4f, 0xd4f },
        { 0xd79, 0xd79 }, { 0xdf4, 0xdf4 }, { 0xe3f, 0xe3f }, { 0xe4f, 0xe4f },
        { 0xe5a, 0xe5b }, { 0xf01, 0xf17 }, { 0xf1a, 0xf1f }, { 0xf34, 0xf34 },
        { 0xf36, 0xf36 }, { 0xf38, 0xf38 }, { 0xf3a, 0xf3d }, { 0xf85, 0xf85 },
        { 0xfbe, 0xfc5 }, { 0xfc7, 0xfcc }, { 0xfce, 0xfda }, { 0x104a, 0x104f },
        { 0x109e, 0x109f }, { 0x10fb, 0x10fb }, { 0x1360, 0x1368 }, { 0x1390, 0x1399 },
        { 0x1400, 0x1400 }, { 0x166d, 0x166e }, { 0x1680, 0x1680 }, { 0x169b, 0x169c },
        { 0x16eb, 0x16ed }, { 0x1735, 0x1736 }, { 0x17d4, 0x17d6 }, { 0x17d8, 0x17db },
        { 0x1800, 0x180a }, { 0x180e, 0x180e }, { 0x1940, 0x1940 }, { 0x1944, 0x1945 },
        { 0x19de, 0x19ff }, { 0x1a1e, 0x1a1f }, { 0x1aa0, 0x1aa6 }, { 0x1aa8, 0x1aad },
        { 0x1b4e, 0x1b4f }, { 0x1b5a, 0x1b6a }, { 0x1b74, 0x1b7f }, { 0x1bfc, 0x1bff },
        { 0x1c3b, 0x1c3f }, { 0x1c7e, 0x1c7f }, { 0x1cc0, 0x1cc7 }, { 0x1cd3, 0x1cd3 },
        { 0x1fbd, 0x1fbd }, { 0x1fbf, 0x1fc1 }, { 0x1fcd, 0x1fcf }, { 0x1fdd, 0x1fdf },
        { 0x1fed, 0x1fef }, { 0x1ffd, 0x1ffe }, { 0x2000, 0x2064 }, { 0x2066, 0x206f },
        { 0x207a, 0x207e }, { 0x208a, 0x208e }, { 0x20a0, 0x20c1 }, { 0x2100, 0x2101 },
        { 0x2103, 0x2106 }, { 0x2108, 0x2109 }, { 0x2114, 0x2114 }, { 0x2116, 0x2118 },
        { 0x211e, 0x2123 }, { 0x2125, 0x2125 }, { 0x2127, 0x2127 }, { 0x2129, 0x2129 },
        { 0x212e, 0x212e }, { 0x213a, 0x213b }, { 0x2140, 0x2144 }, { 0x214a, 0x214d },
        { 0x214f, 0x214f }, { 0x218a, 0x218b }, { 0x2190, 0x2429 }, { 0x2440, 0x244a },
        { 0x249c, 0x24e9 }, { 0x2500, 0x2775 }, { 0x2794, 0x2b73 }, { 0x2b76, 0x2bff },
        { 0x2ce5, 0x2cea }, { 0x2cf9, 0x2cfc }, { 0x2cfe, 0x2cff }, { 0x2d70, 0x2d70 },
        { 0x2e00, 0x2e2e }, { 0x2e30, 0x2e5d }, { 0x2e80, 0x2e99 }, { 0x2e9b, 0x2ef3 },
        { 0x2f00, 0x2fd5 }, { 0x2ff0, 0x3004 }, { 0x3008, 0x3020 }, { 0x3030, 0x3030 },
        { 0x3036, 0x3037 }, { 0x303d, 0x303f }, { 0x309b, 0x309c }, { 0x30a0, 0x30a0 },
        { 0x30fb, 0x30fb }, { 0x3190, 0x3191 }, { 0x3196, 0x319f }, { 0x31c0, 0x31e5 },
        { 0x31ef, 0x31ef }, { 0x3200, 0x321e }, { 0x322a, 0x3247 }, { 0x3250, 0x3250 },
        { 0x3260, 0x327f }, { 0x328a, 0x32b0 }, { 0x32c0, 0x33ff }, { 0x4dc0, 0x4dff },
        { 0xa490, 0xa4c6 }, { 0xa4fe, 0xa4ff }, { 0xa60d, 0xa60f }, { 0xa673, 0xa673 },
        { 0xa67e, 0xa67e }, { 0xa6f2, 0xa6f7 }, { 0xa700, 0xa716 }, { 0xa720, 0xa721 },
        { 0xa789, 0xa78a }, { 0xa828, 0xa82b }, { 0xa836, 0xa839 }, { 0xa874, 0xa877 },
        { 0xa8ce, 0xa8cf }, { 0xa8f8, 0xa8fa }, { 0xa8fc, 0xa8fc }, { 0xa92e, 0xa92f },
        { 0xa95f, 0xa95f }, { 0xa9c1, 0xa9cd }, { 0xa9de, 0xa9df }, { 0xaa5c, 0xaa5f },
        { 0xaa77, 0xaa79 }, { 0xaade, 0xaadf }, { 0xaaf0, 0xaaf1 }, { 0xab5b, 0xab5b },
        { 0xab6a, 0xab6b }, { 0xabeb, 0xabeb }, { 0xfb29, 0xfb29 }, { 0xfbb2, 0xfbd2 },
        { 0xfd3e, 0xfd4f }, { 0xfd90, 0xfd91 }, { 0xfdc8, 0xfdcf }, { 0xfdfc, 0xfdff },
        { 0xfe0e, 0xfe19 }, { 0xfe30, 0xfe52 }, { 0xfe54, 0xfe66 }, { 0xfe68, 0xfe6b },
        { 0xfeff, 0xfeff }, { 0xff01, 0xff0f }, { 0xff1a, 0xff20 }, { 0xff3b, 0xff40 },
        { 0xff5b, 0xff65 }, { 0xffe0, 0xffe6 }, { 0xffe8, 0xffee }, { 0xfff9, 0xfffd },
        { 0x10100, 0x10102 }, { 0x10137, 0x1013f }, { 0x10179, 0x10189 }, { 0x1018c, 0x1018e },
        { 0x10190, 0x1019c }, { 0x101a0, 0x101a0 }, { 0x101d0, 0x101fc }, { 0x1039f, 0x1039f },
        { 0x103d0, 0x103d0 }, { 0x1056f, 0x1056f }, { 0x10857, 0x10857 }, { 0x10877, 0x10878 },
        { 0x1091f, 0x1091f }, { 0x1093f, 0x1093f }, { 0x10a50, 0x10a58 }, { 0x10a7f, 0x10a7f },
        { 0x10ac8, 0x10ac8 }, { 0x10af0, 0x10af6 }, { 0x10b39, 0x10b3f }, { 0x10b99, 0x10b9c },
        { 0x10d6e, 0x10d6e }, { 0x10d8e, 0x10d8f }, { 0x10ead, 0x10ead }, { 0x10ed0, 0x10ed8 },
        { 0x10f55, 0x10f59 }, { 0x10f86, 0x10f89 }, { 0x11047, 0x1104d }, { 0x110bb, 0x110c1 },
        { 0x110cd, 0x110cd }, { 0x11140, 0x11143 }, { 0x11174, 0x11175 }, { 0x111c5, 0x111c8 },
        { 0x111cd, 0x111cd }, { 0x111db, 0x111db }, { 0x111dd, 0x111df }, { 0x11238, 0x1123d },
        { 0x112a9, 0x112a9 }, { 0x113d4, 0x113d5 }, { 0x113d7, 0x113d8 }, { 0x1144b, 0x1144f },
        { 0x1145a, 0x1145b }, { 0x1145d, 0x1145d }, { 0x114c6, 0x114c6 }, { 0x115c1, 0x115d7 },
        { 0x11641, 0x11643 }, { 0x11660, 0x1166c }, { 0x116b9, 0x116b9 }, { 0x1173c, 0x1173f },
        { 0x1183b, 0x1183b }, { 0x11944, 0x11946 }, { 0x119e2, 0x119e2 }, { 0x11a3f, 0x11a46 },
        { 0x11a9a, 0x11a9c }, { 0x11a9e, 0x11aa2 }, { 0x11b00, 0x11b09 }, { 0x11be1, 0x11be1 },
        { 0x11c41, 0x11c45 }, { 0x11c70, 0x11c71 }, { 0x11ef7, 0x11ef8 }, { 0x11f43, 0x11f4f },
        { 0x11fd5, 0x11ff1 }, { 0x11fff, 0x11fff }, { 0x12470, 0x12474 }, { 0x12ff1, 0x12ff2 },
        { 0x13430, 0x1343f }, { 0x16a6e, 0x16a6f }, { 0x16af5, 0x16af5 }, { 0x16b37, 0x16b3f },
        { 0x16b44, 0x16b45 }, { 0x16d6d, 0x16d6f }, { 0x16e97, 0x16e9a }, { 0x16fe2, 0x16fe2 },
        { 0x1bc9c, 0x1bc9c }, { 0x1bc9f, 0x1bca3 }, { 0x1cc00, 0x1ccef }, { 0x1ccfa, 0x1ccfc },
        { 0x1cd00, 0x1ceb3 }, { 0x1ceba, 0x1ced0 }, { 0x1cee0, 0x1cef0 }, { 0x1cf50, 0x1cfc3 },
        { 0x1d000, 0x1d0f5 }, { 0x1d100, 0x1d126 }, { 0x1d129, 0x1d164 }, { 0x1d16a, 0x1d16c },
        { 0x1d173, 0x1d17a }, { 0x1d183, 0x1d184 }, { 0x1d18c, 0x1d1a9 }, { 0x1d1ae, 0x1d1ea },
        { 0x1d200, 0x1d241 }, { 0x1d245, 0x1d245 }, { 0x1d300, 0x1d356 }, { 0x1d6c1, 0x1d6c1 },
        { 0x1d6db, 0x1d6db }, { 0x1d6fb, 0x1d6fb }, { 0x1d715, 0x1d715 }, { 0x1d735, 0x1d735 },
        { 0x1d74f, 0x1d74f }, { 0x1d76f, 0x1d76f }, { 0x1d789, 0x1d789 }, { 0x1d7a9, 0x1d7a9 },
        { 0x1d7c3, 0x1d7c3 }, { 0x1d800, 0x1d9ff }, { 0x1da37, 0x1da3a }, { 0x1da6d, 0x1da74 },
        { 0x1da76, 0x1da83 }, { 0x1da85, 0x1da8b }, { 0x1e14f, 0x1e14f }, { 0x1e2ff, 0x1e2ff },
        { 0x1e5ff, 0x1e5ff }, { 0x1e95e, 0x1e95f }, { 0x1ecac, 0x1ecac }, { 0x1ecb0, 0x1ecb0 },
        { 0x1ed2e, 0x1ed2e }, { 0x1eef0, 0x1eef1 }, { 0x1f000, 0x1f02b }, { 0x1f030, 0x1f093 },
        { 0x1f0a0, 0x1f0ae }, { 0x1f0b1, 0x1f0bf }, { 0x1f0c1, 0x1f0cf }, { 0x1f0d1, 0x1f0f5 },
        { 0x1f10d, 0x1f1ad }, { 0x1f1e6, 0x1f202 }, { 0x1f210, 0x1f23b }, { 0x1f240, 0x1f248 },
        { 0x1f250, 0x1f251 }, { 0x1f260, 0x1f265 }, { 0x1f300, 0x1f6d8 }, { 0x1f6dc, 0x1f6ec },
        { 0x1f6f0, 0x1f6fc }, { 0x1f700, 0x1f7d9 }, { 0x1f7e0, 0x1f7eb }, { 0x1f7f0, 0x1f7f0 },
        { 0x1f800, 0x1f80b }, { 0x1f810, 0x1f847 }, { 0x1f850, 0x1f859 }, { 0x1f860, 0x1f887 },
        { 0x1f890, 0x1f8ad }, { 0x1f8b0, 0x1f8bb }, { 0x1f8c0, 0x1f8c1 }, { 0x1f8d0, 0x1f8d8 },
        { 0x1f900, 0x1fa57 }, { 0x1fa60, 0x1fa6d }, { 0x1fa70, 0x1fa7c }, { 0x1fa80, 0x1fa8a },
        { 0x1fa8e, 0x1fac6 }, { 0x1fac8, 0x1fac8 }, { 0x1facd, 0x1fadc }, { 0x1fadf, 0x1faea },
        { 0x1faef, 0x1faf8 }, { 0x1fb00, 0x1fb92 }, { 0x1fb94, 0x1fbef }, { 0x1fbfa, 0x1fbfa },
        { 0xe0001, 0xe0001 }, { 0xe0020, 0xe007f },
    };
    // Unicode category N outside ASCII delimits English keywords but belongs to unknown keys.
    static constexpr Range numbering[] = {
        { 0xb2, 0xb3 }, { 0xb9, 0xb9 }, { 0xbc, 0xbe }, { 0x660, 0x669 },
        { 0x6f0, 0x6f9 }, { 0x7c0, 0x7c9 }, { 0x966, 0x96f }, { 0x9e6, 0x9ef },
        { 0x9f4, 0x9f9 }, { 0xa66, 0xa6f }, { 0xae6, 0xaef }, { 0xb66, 0xb6f },
        { 0xb72, 0xb77 }, { 0xbe6, 0xbf2 }, { 0xc66, 0xc6f }, { 0xc78, 0xc7e },
        { 0xce6, 0xcef }, { 0xd58, 0xd5e }, { 0xd66, 0xd78 }, { 0xde6, 0xdef },
        { 0xe50, 0xe59 }, { 0xed0, 0xed9 }, { 0xf20, 0xf33 }, { 0x1040, 0x1049 },
        { 0x1090, 0x1099 }, { 0x1369, 0x137c }, { 0x16ee, 0x16f0 }, { 0x17e0, 0x17e9 },
        { 0x17f0, 0x17f9 }, { 0x1810, 0x1819 }, { 0x1946, 0x194f }, { 0x19d0, 0x19da },
        { 0x1a80, 0x1a89 }, { 0x1a90, 0x1a99 }, { 0x1b50, 0x1b59 }, { 0x1bb0, 0x1bb9 },
        { 0x1c40, 0x1c49 }, { 0x1c50, 0x1c59 }, { 0x2070, 0x2070 }, { 0x2074, 0x2079 },
        { 0x2080, 0x2089 }, { 0x2150, 0x2182 }, { 0x2185, 0x2189 }, { 0x2460, 0x249b },
        { 0x24ea, 0x24ff }, { 0x2776, 0x2793 }, { 0x2cfd, 0x2cfd }, { 0x3007, 0x3007 },
        { 0x3021, 0x3029 }, { 0x3038, 0x303a }, { 0x3192, 0x3195 }, { 0x3220, 0x3229 },
        { 0x3248, 0x324f }, { 0x3251, 0x325f }, { 0x3280, 0x3289 }, { 0x32b1, 0x32bf },
        { 0xa620, 0xa629 }, { 0xa6e6, 0xa6ef }, { 0xa830, 0xa835 }, { 0xa8d0, 0xa8d9 },
        { 0xa900, 0xa909 }, { 0xa9d0, 0xa9d9 }, { 0xa9f0, 0xa9f9 }, { 0xaa50, 0xaa59 },
        { 0xabf0, 0xabf9 }, { 0xff10, 0xff19 }, { 0x10107, 0x10133 }, { 0x10140, 0x10178 },
        { 0x1018a, 0x1018b }, { 0x102e1, 0x102fb }, { 0x10320, 0x10323 }, { 0x10341, 0x10341 },
        { 0x1034a, 0x1034a }, { 0x103d1, 0x103d5 }, { 0x104a0, 0x104a9 }, { 0x10858, 0x1085f },
        { 0x10879, 0x1087f }, { 0x108a7, 0x108af }, { 0x108fb, 0x108ff }, { 0x10916, 0x1091b },
        { 0x109bc, 0x109bd }, { 0x109c0, 0x109cf }, { 0x109d2, 0x109ff }, { 0x10a40, 0x10a48 },
        { 0x10a7d, 0x10a7e }, { 0x10a9d, 0x10a9f }, { 0x10aeb, 0x10aef }, { 0x10b58, 0x10b5f },
        { 0x10b78, 0x10b7f }, { 0x10ba9, 0x10baf }, { 0x10cfa, 0x10cff }, { 0x10d30, 0x10d39 },
        { 0x10d40, 0x10d49 }, { 0x10e60, 0x10e7e }, { 0x10f1d, 0x10f26 }, { 0x10f51, 0x10f54 },
        { 0x10fc5, 0x10fcb }, { 0x11052, 0x1106f }, { 0x110f0, 0x110f9 }, { 0x11136, 0x1113f },
        { 0x111d0, 0x111d9 }, { 0x111e1, 0x111f4 }, { 0x112f0, 0x112f9 }, { 0x11450, 0x11459 },
        { 0x114d0, 0x114d9 }, { 0x11650, 0x11659 }, { 0x116c0, 0x116c9 }, { 0x116d0, 0x116e3 },
        { 0x11730, 0x1173b }, { 0x118e0, 0x118f2 }, { 0x11950, 0x11959 }, { 0x11bf0, 0x11bf9 },
        { 0x11c50, 0x11c6c }, { 0x11d50, 0x11d59 }, { 0x11da0, 0x11da9 }, { 0x11de0, 0x11de9 },
        { 0x11f50, 0x11f59 }, { 0x11fc0, 0x11fd4 }, { 0x12400, 0x1246e }, { 0x16130, 0x16139 },
        { 0x16a60, 0x16a69 }, { 0x16ac0, 0x16ac9 }, { 0x16b50, 0x16b59 }, { 0x16b5b, 0x16b61 },
        { 0x16d70, 0x16d79 }, { 0x16e80, 0x16e96 }, { 0x16ff4, 0x16ff6 }, { 0x1ccf0, 0x1ccf9 },
        { 0x1d2c0, 0x1d2d3 }, { 0x1d2e0, 0x1d2f3 }, { 0x1d360, 0x1d378 }, { 0x1d7ce, 0x1d7ff },
        { 0x1e140, 0x1e149 }, { 0x1e2f0, 0x1e2f9 }, { 0x1e4f0, 0x1e4f9 }, { 0x1e5f1, 0x1e5fa },
        { 0x1e8c7, 0x1e8cf }, { 0x1e950, 0x1e959 }, { 0x1ec71, 0x1ecab }, { 0x1ecad, 0x1ecaf },
        { 0x1ecb1, 0x1ecb4 }, { 0x1ed01, 0x1ed2d }, { 0x1ed2f, 0x1ed3d }, { 0x1f100, 0x1f10c },
        { 0x1fbf0, 0x1fbf9 },
    };
    const auto contains = [code](const auto & ranges) {
        const auto range = std::lower_bound(std::begin(ranges), std::end(ranges), code,
                                            [](const Range & entry, unsigned value) { return entry.last < value; });
        return range != std::end(ranges) && range->first <= code;
    };
    return contains(separators) || (english_keywords && contains(numbering));
}

static std::vector<std::string> yue2_wordless_words(const std::string & label, bool english_keywords = false) {
    std::vector<std::string> words;
    std::string              word;
    for (size_t i = 0; i < label.size();) {
        size_t        start = i;
        unsigned char c     = label[i++];
        if (yue2_wordless_alpha(c) || yue2_wordless_digit(c)) {
            word += (char) (c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : c);
            continue;
        }
        if (c >= 0xc2 && c <= 0xf4) {
            size_t remaining = c < 0xe0 ? 1 : c < 0xf0 ? 2 : 3;
            unsigned code = c & (0x3f >> remaining);
            while (remaining && i < label.size() && (label[i] & 0xc0) == 0x80) {
                code = (code << 6) | (label[i++] & 0x3f);
                remaining--;
            }
            if (!remaining && !yue2_wordless_separator(code, english_keywords)) {
                word.append(label, start, i - start);
                continue;
            }
        }
        if (!word.empty()) {
            words.push_back(word);
            word.clear();
        }
    }
    if (!word.empty()) {
        words.push_back(word);
    }
    return words;
}

static std::string yue2_wordless_kind(const std::string & label) {
    std::vector<std::string> words = yue2_wordless_words(label, true);
    for (size_t i = 0; i < words.size(); i++) {
        if (words[i] == "prechorus" || (words[i] == "pre" && i + 1 < words.size() && words[i + 1] == "chorus")) {
            return "pre-chorus";
        }
    }
    for (const std::string & word : words) {
        if (word == "verse" || word == "chorus" || word == "bridge" || word == "intro" || word == "outro" ||
            word == "interlude") {
            return word;
        }
    }
    // A played section may still have sung lines. Preserve the old English
    // key ("Guitar Solo" != "Piano Solo") when the plan adds a translated
    // description. Never strip meaningful bytes from an unknown section.
    const bool played = std::any_of(words.begin(), words.end(), [](const std::string & word) {
        return word == "break" || word == "solo" || word == "instrumental";
    });
    std::string key = label;
    if (played) {
        for (char & c : key) {
            if ((unsigned char) c >= 0x80) c = ' ';
        }
    }
    std::string all;
    for (const std::string & word : yue2_wordless_words(key)) {
        all += (all.empty() ? "" : " ") + word;
    }
    return all;
}

static bool yue2_wordless_played(const std::string & label) {
    for (const std::string & word : yue2_wordless_words(label, true)) {
        if (word == "intro" || word == "outro" || word == "instrumental" || word == "solo" || word == "break" ||
            word == "interlude") {
            return true;
        }
    }
    return false;
}

static std::vector<Yue2LyricBlock> yue2_wordless_blocks(const std::string & lyrics) {
    std::vector<Yue2LyricBlock> blocks;
    size_t                      from = lyrics.compare(0, 3, "\xef\xbb\xbf") == 0 ? 3 : 0;
    while (from <= lyrics.size()) {
        size_t      nl   = lyrics.find('\n', from);
        std::string line = lyrics.substr(from, nl == std::string::npos ? std::string::npos : nl - from);
        from             = nl == std::string::npos ? lyrics.size() + 1 : nl + 1;
        size_t a         = line.find_first_not_of(" \t\r");
        size_t b         = line.find_last_not_of(" \t\r");
        if (a == std::string::npos) {
            continue;
        }
        line = line.substr(a, b - a + 1);
        if (line.size() >= 2 && line.front() == '[' && line.back() == ']') {
            blocks.push_back({ yue2_wordless_kind(line.substr(1, line.size() - 2)), false });
            continue;
        }
        if (!blocks.empty()) {
            for (unsigned char c : line) {
                if (yue2_wordless_alpha(c) || yue2_wordless_digit(c) || c >= 0x80) {
                    blocks.back().sung = true;
                    break;
                }
            }
        }
    }
    return blocks;
}

// The notes of a vocal line as rests of the same length; chord symbols, inline
// fields, bar lines and rests stay as they are.
static std::string yue2_wordless_rest_line(const std::string & line) {
    std::string out;
    size_t      i = 0;
    while (i < line.size()) {
        char c = line[i];
        if (c == '"') {
            size_t close = line.find('"', i + 1);
            size_t end   = close == std::string::npos ? line.size() : close + 1;
            out += line.substr(i, end - i);
            i = end;
            continue;
        }
        if (c == '[' && i + 2 < line.size() && yue2_wordless_alpha(line[i + 1]) &&
            line[i + 2] == ':') {
            size_t close = line.find(']', i);
            size_t end   = close == std::string::npos ? line.size() : close + 1;
            out += line.substr(i, end - i);
            i = end;
            continue;
        }
        size_t at = i;
        while (at < line.size() && (line[at] == '^' || line[at] == '_' || line[at] == '=')) {
            at++;
        }
        if (at < line.size() && std::strchr("ABCDEFGabcdefg", line[at]) && line[at] != '\0') {
            at++;
            while (at < line.size() && (line[at] == ',' || line[at] == '\'')) {
                at++;
            }
            size_t digits = at;
            while (at < line.size() && yue2_wordless_digit(line[at])) {
                at++;
            }
            out += 'z';
            out += line.substr(digits, at - digits);
            if (at < line.size() && line[at] == '-') {
                at++;
            }
            i = at;
            continue;
        }
        out += c;
        i++;
    }
    return out;
}

// A tie at the end of a sung line cannot run into a rest
static void yue2_wordless_untie(std::string * line) {
    size_t at = line->find_last_not_of(" \t|\r");
    if (at != std::string::npos && (*line)[at] == '-') {
        line->erase(at, 1);
    }
}

// The plan with its unsung sections' vocal notes made rests; the plan itself
// when the lyrics carry no section tags to tell them by.
static std::string yue2_score_silence_unsung(const std::string & abc, const std::string & lyrics) {
    std::vector<Yue2LyricBlock> blocks = yue2_wordless_blocks(lyrics);
    if (blocks.empty()) {
        return abc;
    }
    std::vector<std::string> lines;
    size_t                   from = abc.compare(0, 3, "\xef\xbb\xbf") == 0 ? 3 : 0;
    std::string              out  = abc.substr(0, from);
    while (from < abc.size()) {
        size_t nl = abc.find('\n', from);
        lines.push_back(abc.substr(from, nl == std::string::npos ? std::string::npos : nl - from));
        from = nl == std::string::npos ? abc.size() : nl + 1;
    }
    size_t      next      = 0;
    bool        silent    = false;
    bool        vocal     = false;
    long        last_sung = -1;
    std::string voice;
    for (size_t index = 0; index < lines.size(); index++) {
        std::string & line = lines[index];
        if (line.compare(0, 2, "% ") == 0) {
            std::string label = line.substr(2);
            std::string kind  = yue2_wordless_kind(label);
            size_t      found = kind.empty() ? blocks.size() : next;
            while (found < blocks.size() && blocks[found].kind != kind) {
                found++;
            }
            if (found < blocks.size()) {
                next   = found + 1;
                silent = !blocks[found].sung;
            } else {
                silent = yue2_wordless_played(label);
            }
            continue;
        }
        if (line.size() >= 2 && line[0] == 'V' && line[1] == ':') {
            std::string name = line.substr(2);
            size_t      a    = name.find_first_not_of(" \t");
            name             = a == std::string::npos ? std::string() : name.substr(a);
            vocal            = name.compare(0, 5, "Vocal") == 0;
            continue;
        }
        if (!vocal || line.empty() || line[0] == '%' || line.find('|') == std::string::npos ||
            (line.size() >= 2 && yue2_wordless_alpha(line[0]) && line[1] == ':')) {
            continue;
        }
        if (silent) {
            if (last_sung >= 0) {
                yue2_wordless_untie(&lines[(size_t) last_sung]);
                last_sung = -1;
            }
            line = yue2_wordless_rest_line(line);
        } else {
            last_sung = (long) index;
        }
    }
    for (size_t index = 0; index < lines.size(); index++) {
        out += lines[index];
        if (index + 1 < lines.size() || (!abc.empty() && abc.back() == '\n')) {
            out += '\n';
        }
    }
    return out;
}
