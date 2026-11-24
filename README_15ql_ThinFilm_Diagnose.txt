HERO 211 15ql - BiDir Glass Thin Film Diagnose (Quellpaket)
Grundlage: HERO_211_15qk. Dieses Paket enthaelt keinen fertigen Windows-Build.

Ziel: Referenz fuer einen nicht absorbierenden, glatten dielektrischen Film
auf GLASS, nur Diagnose. Keine Anwendung der Referenz auf den Film, BSDF,
Sample-Auswahl, PDFs, MIS, RR oder Zufallszahlen. Die bisherige LuxCore-
Thinfilm-Berechnung bleibt sichtbar, sofern Thin Film aktiviert ist.

BiDir CPU, ML HERO und Enable Diagnostics + Current Diagnostics aktivieren.
Im Glass Node Thin Film Coating einschalten, Thickness > 0 und Film-IOR setzen.
Im Log nach phase15ql THINFILM_REFERENCE oder THINFILM_SKIP suchen.
Je Seite werden maximal die ersten 64 realen Glass-Parent-Samples untersucht;
nur HERO-Parent-Wellenlaenge, keine Packet-/Child- oder MIS-Validierung.
SKIP meldet fehlende gueltige Wellenlaenge oder deaktivierten Film.

Die Referenz gibt Rs/Rp/R und T=1-R aus; T ist keine unabhaengige
Energiepruefung. Fuer TIR und evaneszente Schichten werden komplexe
Wellenvektoren verwendet. Grenzfall exakt streifender Einfall/analytisch
singulaere Grenzfaelle werden als reference_valid=0 ausgewiesen.
Die Tests pruefen analytische Faelle, Frustrated TIR, Grenzen und Reziprozitaet.
Gruene Referenzwerte bestaetigen noch nicht die Renderer-Integration,
PDF-/MIS-Richtigkeit, mehrwelligen Transport oder Bildkorrektheit.

Eigenstaendiger Referenztest (C++11):
g++ -std=c++11 -Wall -Wextra -pedantic -Iinclude tests/thinfilm15ql_reference_test.cpp -o thinfilm15ql_test
./thinfilm15ql_test

Validiert: eigenstaendiger C++-Referenztest unter Linux erfolgreich.
NICHT validiert: LuxCore-Gesamtbuild, Windows-Build, Blender-Render, Loglauf,
Bildidentitaet und Laufzeitkosten. Das Quellpaket ist ein bestehendes Quell-
Overlay ohne Root-CMake-Projekt und benoetigt eure bestehende Buildumgebung.
