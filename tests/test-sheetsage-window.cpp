#include "sheetsage-window.h"

#include <cstdio>

int main() {
    const struct {
        double accepted, overlap, lookahead, expected;
    } cases[] = {
        {   0.0, 200.0, 100.0,   0.0 },
        {  35.0, 200.0, 100.0,   0.0 },
        {  99.9, 200.0, 100.0,   0.0 },
        { 100.0, 200.0, 100.0,   0.0 },
        { 100.5, 200.0, 100.0,   0.5 },
        { 200.0, 200.0, 100.0, 100.0 },
        { 300.0, 200.0, 100.0, 200.0 },
        { 400.0, 200.0, 100.0, 300.0 },
        {  35.0, 150.0,  90.0,   0.0 },
        {  75.0, 150.0,  90.0,  15.0 },
    };
    int checked = 0;
    for (const auto & test : cases) {
        double start = ss2_next_window_start(test.accepted, test.overlap, test.lookahead);
        if (start != test.expected) {
            fprintf(stderr, "accepted=%g overlap=%g lookahead=%g: expected %g, got %.17g\n",
                    test.accepted, test.overlap, test.lookahead, test.expected, start);
            return 1;
        }
        checked++;
    }
    printf("SheetSage window: %d cases passed\n", checked);
    return 0;
}
