ML LuxCore HERO - RTPATHOCL/TILEPATHOCL HERO State Fix
======================================================

Problem
-------
Der GPU-Viewport verwendet RTPATHOCL. Dieser Pfad erzeugt seine Kamerapfade
direkt im gemeinsamen Init()-Kernel und durchlaeuft nicht
MK_GENERATE_CAMERA_RAY. Die HERO-Zustandsfelder wurden daher vor dem ersten
Pfad nicht definiert initialisiert. Besonders mlCudaHeroRGBApplied konnte
bereits ungleich Null sein, wodurch die spektrale Faerbung uebersprungen wurde.

Korrektur
----------
Unmittelbar vor GenerateEyePath() initialisiert Init() nun fuer jeden gueltigen
Pfad:

CUDA:
- mlDispersionWaveLength = -1
- mlDispersionSampleWeight = 1
- mlCudaHeroRGBApplied = 0

OpenCL:
- mlDispersionWaveLength = -1
- mlDispersionSampleWeight = 1
- mlDispersionUsed = 0
- mlDispersionSnapshotTaken = 0

Wirkung
-------
- RTPATHOCL GPU-Viewport startet mit definiertem HERO-Zustand.
- TILEPATHOCL startet ebenfalls mit definiertem HERO-Zustand.
- PATHOCL behaelt seine bestehende Initialisierung fuer Folgepfade.
- Keine zusaetzlichen Sampler-Dimensionen, Samples oder Strahlen.
- Keine Aenderung an HERO-Wellenlaengenphysik oder Materialauswertung.
