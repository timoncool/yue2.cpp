#include "score-wordless.h"

#include <cstdio>

int main() {
    const struct {
        const char * name;
        const char * lyrics;
        const char * abc;
        const char * expected;
    } cases[] = {
        { "sung break with a plan description", "[Break]\nSing",
          "% Break (랩)\nV:Vocal\nC2|",
          "% Break (랩)\nV:Vocal\nC2|" },
        { "sung solo and instrumental with descriptions", "[Solo (독주)]\nOh\n[Instrumental]\nAh",
          "% Solo\nV:Vocal\nC2|\n% Instrumental (演奏)\nE2|",
          "% Solo\nV:Vocal\nC2|\n% Instrumental (演奏)\nE2|" },
        { "different English solos stay distinct", "[Guitar Solo]\n[Piano Solo]\nSing",
          "% Piano Solo\nV:Vocal\nC2|",
          "% Piano Solo\nV:Vocal\nC2|" },
        { "omitted intro", "[전주]\n[후렴]\n사랑해",
          "% 후렴\nV:Vocal\nC2 D2|\n",
          "% 후렴\nV:Vocal\nC2 D2|\n" },
        { "same number", "[전주 1]\n[후렴 1]\n사랑해",
          "% 후렴 1\nV:Vocal\nC2 D2|\n",
          "% 후렴 1\nV:Vocal\nC2 D2|\n" },
        { "attached fullwidth verse number", "[Verse１]\nSing\n[Verse 2]",
          "% Verse\nV:Vocal\nC2|",
          "% Verse\nV:Vocal\nC2|" },
        { "numbered english plan", "[Pre-Chorus]\n[Chorus]\nSing",
          "% Intro٢\nV:Vocal\nC2|\n% Pre-ChorusⅢ\nD2|\n% Chorus\nE2|\n",
          "% Intro٢\nV:Vocal\nz2|\n% Pre-ChorusⅢ\nz2|\n% Chorus\nE2|\n" },
        { "distinct unknown numbers", "[후렴１]\n[후렴２]\n사랑해",
          "% 후렴２\nV:Vocal\nC2|",
          "% 후렴２\nV:Vocal\nC2|" },
        { "accent", "[Sí]\n[Só]\nAmor",
          "% Só\nV:Vocal\nC2 D2|\n",
          "% Só\nV:Vocal\nC2 D2|\n" },
        { "empty", "[]\n[Verse]\nSing",
          "% \nV:Vocal\nC2 D2|\n",
          "% \nV:Vocal\nC2 D2|\n" },
        { "punctuation", "[...]\n[Verse]\nSing",
          "% ???\nV:Vocal\nC2 D2|\n",
          "% ???\nV:Vocal\nC2 D2|\n" },
        { "unicode punctuation", "[—…]\n[Verse]\nSing",
          "% —…\nV:Vocal\nC2 D2|\n",
          "% —…\nV:Vocal\nC2 D2|\n" },
        { "section sign", "[§]\n[Verse]\nSing",
          "% §\nV:Vocal\nC2 D2|\n",
          "% §\nV:Vocal\nC2 D2|\n" },
        { "pilcrow", "[¶]\n[Verse]\nSing",
          "% ¶\nV:Vocal\nC2 D2|\n",
          "% ¶\nV:Vocal\nC2 D2|\n" },
        { "decorated intro", "[Verse]\nSing",
          "% Intro♪\nV:Vocal\nC2 D2|\n",
          "% Intro♪\nV:Vocal\nz2 z2|\n" },
        { "decorated sections", "[Verse 1]\n[Chorus]\nSing\n[Chorus]",
          "% ♫Verse\nV:Vocal\nC2|\n% Chorus\U0001D11E\nD2|\n% Chorus\nE2|\n",
          "% ♫Verse\nV:Vocal\nz2|\n% Chorus\U0001D11E\nD2|\n% Chorus\nz2|\n" },
        { "english kinds", "[Verse 1]\nSing\n[Pre-Chorus]\n[Chorus]\nAgain\n[Verse 2]\nOnce more",
          "% Quiet INTRO\nV:Vocal\nC2 D2|\n% verse\nE4|\n% PreChorus\nF4|\n% Loud Chorus\nG4|\n% Verse\nA4|\n% Outro\nB4|",
          "% Quiet INTRO\nV:Vocal\nz2 z2|\n% verse\nE4|\n% PreChorus\nz4|\n% Loud Chorus\nG4|\n% Verse\nA4|\n% Outro\nz4|" },
        { "exact unknown", "[전주]\n[후렴]\n사랑해",
          "% 전주\nV:Vocal\nC2 D2|\n% 후렴\nE4|\n",
          "% 전주\nV:Vocal\nz2 z2|\n% 후렴\nE4|\n" },
        { "repeated tag", "[후렴]\n사랑해\n[후렴]\n[후렴]\n사랑해",
          "% 후렴\nV:Vocal\nC2|\n% 후렴\nD2|\n% 후렴\nE2|\n",
          "% 후렴\nV:Vocal\nC2|\n% 후렴\nz2|\n% 후렴\nE2|\n" },
        { "BOM and CRLF", "\xef\xbb\xbf[전주]\r\n[후렴]\r\n사랑해\r\n",
          "\xef\xbb\xbf% 전주\r\nV:Vocal\r\nC2 D2|\r\n% 후렴\r\nE4|\r\n",
          "\xef\xbb\xbf% 전주\r\nV:Vocal\r\nz2 z2|\r\n% 후렴\r\nE4|\r\n" },
        { "instrumental and tie", "[Verse]\r\nSing\r\n[Instrumental]\r\n[Chorus]\r\nAgain",
          "% Verse\r\nV:Vocal\r\nC4-|\r\n% Instrumental\r\n\"Am\"^D,2 e'2|\r\n"
          "V:Piano\r\n\"Dm\"D2 F2|\r\nV:Bass\r\n\"G\"G,4|\r\n% Chorus\r\nV:Vocal\r\nG4|\r\n",
          "% Verse\r\nV:Vocal\r\nC4|\r\n% Instrumental\r\n\"Am\"z2 z2|\r\n"
          "V:Piano\r\n\"Dm\"D2 F2|\r\nV:Bass\r\n\"G\"G,4|\r\n% Chorus\r\nV:Vocal\r\nG4|\r\n" },
    };
    int checked = 0;
    for (const auto & test : cases) {
        std::string actual = yue2_score_silence_unsung(test.abc, test.lyrics);
        if (actual != test.expected) {
            fprintf(stderr, "%s: expected [%s], got [%s]\n", test.name, test.expected, actual.c_str());
            return 1;
        }
        checked++;
    }
    printf("YuE2 wordless: %d scenarios passed\n", checked);
    return 0;
}
