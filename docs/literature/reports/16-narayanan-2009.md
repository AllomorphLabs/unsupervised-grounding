# Source 16: De-anonymizing Social Networks (Narayanan & Shmatikov)

- **Read:** Full text of the arXiv PDF (main text, references, Appendices A-F). The four figures (1-4) are not in the PDF text (they are external PNGs), so only their captions and the prose about them were read.
- **Version:** arXiv 0903.3276v1, 19 Mar 2009 (IEEE S&P 2009).

## What it does
The paper asks whether an anonymised social-network graph can be re-identified using a different, partly overlapping graph in which the nodes are labelled. It models an attacker with an auxiliary graph and gives a two-stage algorithm: find a few seed nodes known to be in both graphs, then propagate the mapping using only graph topology. It tests this on perturbed subgraph pairs of one real network, and on Flickr (auxiliary) against Twitter (anonymous target). Success is scored against a ground-truth mapping built from matching usernames and names.

## Data and pairing
- Modalities or data sources aligned: two graphs (Flickr "contact" and Twitter "follow" relationships; also subgraph pairs of LiveJournal). Same modality, graph topology only.
- Are the models trained on the same data, on different data from the same source, or on different modalities? Not a learned-model setting; no training. The two graphs are different networks with partly overlapping membership. In the controlled experiments, both graphs are derived from one real graph by sampling nodes and deleting edges independently.
- **Is any paired data used:** Yes, seed pairs anchor the match. "the attacker identifies a small number of 'seed' nodes which are present both in the anonymous target graph and the attacker's auxiliary graph, and maps them to each other." (Section 5). "between 30 and 150 seeds are sufficient for networks with 10^5 to 10^6 members" (footnote 2, Section 4.3). In the Flickr-Twitter run: "Our seed mapping consisted of 150 pairs of nodes selected randomly from µ(G)" (Section 6.2.2). Seeds are taken from the ground truth. The propagation stage "takes as input two graphs ... and a partial 'seed' mapping" (Section 5.2). Hyperparameter selection (theta) is not described.
- Is there a known ground truth for the alignment, and how is it scored? Yes. Controlled runs have a known overlap by construction. For Flickr-Twitter, ground truth is "based on exact matches in either the username, or name field", giving "around 27,000 mappings", with "error rate ... well under 5%" on a sample (Section 6.2.2). Score is centrality-weighted (degree) success and error rate (Definition 4, Section 4.5).

## Symmetries and errors
- Does it discuss symmetries, automorphisms or unresolvable ambiguities? Only in related work, about defences: "Hay et al. require nodes to be automorphically equivalent [38], i.e., there must exist automorphisms of the graph that map each of k nodes to one another. This is an extremely strong structural requirement" (Section 3). It is a defence design, not part of the paper's own method or analysis. The k-copies example: "simply creating k copies of the graph technically prevents de-anonymization and even satisfies naive syntactic definitions such as k-anonymity" (Section 4.5).
- **Does it predict, in advance, which items will be confused?** No. Not stated.
- Does it measure which items get confused, and relate that to any property of the data? Partly, after the fact, by error type (Section 6.2.2): "41% of the incorrectly identified mappings (5% overall) were mapped to nodes which are at a distance 1 from the true mapping"; "55% ... were mapped to nodes where the same geographic location was reported"; "only 27% (or 3.3% overall) fall into neither category and are completely erroneous." Not related to automorphisms or symmetry.
- Anything resembling near-symmetries, graded confusion, or breaking a symmetry? Not stated. The degree-centrality weighting is justified because singleton nodes cannot be found ("the de-anonymization algorithm clearly has no hope of finding that pair", Section 4.5), but this is not framed as symmetry.

## Partial overlap
- Yes. The model allows the two node sets to differ: "the nodes of his auxiliary network may be a subset, a superset, or overlap with those of the target network" (Section 4.3). The ground truth "need not map every node ... the overlap between Vsan and Vaux may be relatively small" (Section 4.4). Overlap is varied in the experiments: node overlap is a Jaccard coefficient, "partition V randomly into three subsets VA, VB, VC of size (1-αV)/2 |V|, αV |V|, (1-αV)/2 |V|, and set V1 = VA ∪ VB and V2 = VB ∪ VC" (Section 6.2.1), and edges are independently deleted from each copy to set edge overlap. Each side thus has nodes the other lacks. Figures 2-4 use node overlap 25%, edge overlap 50% (captions). Figure 4 caption: "Effect of noise. Node overlap: 25%; Number of seeds: 50". Whether accuracy was swept over node overlap itself is not stated in the text; the plots were not readable.

## Main results
- Flickr to Twitter (Section 6.2.2): "30.8% of the mappings were re-identified correctly, 12.1% were identified incorrectly, and 57% were not identified" (centrality-weighted); abstract: a third of verifiable users re-identified "with only a 12% error rate", though "the overlap in the relationships for these members is less than 15%" (Section 1).
- Seeds: propagation shows a phase transition in the number of seeds: "the selection of seeds determines whether propagation step dies out or not ... but whenever large-scale propagation has been achieved, the re-identification rate stays remarkably constant"; the transition window is "almost completely in the range [15,45]" (Section 6.2.1, Figures 2-3). "when the algorithm dies out, it re-identifies no more than a few dozen nodes correctly."
- Seed finding (Section 5.1, 6.1): brute-force search for a unique k-clique with matching degrees and common-neighbour counts; Figure 1 plots re-identification rate against noise (data not in text).
- Propagation (Section 5.2): for an unmapped node, score each candidate by the number of neighbours already mapped to its neighbours, divided by the square root of degree. A match is accepted only if its eccentricity, (max - second max)/std, is above a threshold theta, and the reverse match agrees. Nodes are revisited as the mapping grows.

## Points that bear on the project
- Seeds are required: "The propagation algorithm takes as input two graphs ... and a partial 'seed' mapping µS" (Section 5.2). The method is not unpaired; the paper states that the number of seeds "depends heavily on the parameters of the graph" and that it "caution[s] against reading too much into the numbers" (Section 6.2.1).
- The ambiguity test is an accept/reject threshold, not an analysis of symmetry: "rejects the match if the eccentricity score is below a threshold" (Section 5.2). A tie between two candidates would give low eccentricity and be left unmapped. Not discussed in terms of automorphisms.
- Partial overlap is built into the model and experiments: "membership partially overlaps" (Section 4.3), with a three-way node split controlling the Jaccard overlap (Section 6.2.1).
- Scoring handles unmatchable nodes: error rate "includes the possibility that µG(v) =⊥ and µ(v) ⁄=⊥" (Definition 4), and success is degree-weighted because singletons "ha[ve] no hope" (Section 4.5).
- Errors were categorised after the fact as near the true node (distance 1) or sharing a location (Section 6.2.2); there was no advance prediction.

## Could not determine
- Figures 1-4 data (not in the PDF text), so the effect of node overlap alone on accuracy, and the exact seed count at the transition, are only as stated in prose and captions.
- How theta was chosen and whether any paired data guided it: not stated.
- Whether structurally equivalent nodes occur in the data or how the algorithm treats exact ties: not stated.
