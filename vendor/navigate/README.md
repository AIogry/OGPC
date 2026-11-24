# Navigate source provenance

`round4_planner.py` is the original unweighted planner from the mechanism-repair run. Its SHA-256 is `360b16f79680f4c4c7c39114f1a0fb1c46a65dc9f411aec68091a4ddaa15a647`. The label reconstruction and training parity checks use this file.

`supervision_source_witnesses.zip` preserves the registered code and supporting files from the 2026-11-18 supervision decomposition run. It has 84 distinct file contents from 20 stage manifests. Two stages share the same manifest digest. The ZIP index maps each manifest's SHA-256 and original relative filename to a member containing the original bytes. OGPC checks those bytes when a historical source directory is outside the checkout. The ZIP serves as checksum evidence. Workers import the OGPC implementation and resource replays compare their scientific outputs against the saved reference arrays.
