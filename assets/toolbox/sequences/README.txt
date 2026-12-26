Vocal sequence analysis | Animal Chatter

Extract the ZIP. Open sequences.ipynb in Jupyter with Python 3.9+, or run
python sequence_tools.py and python parrot_tools.py. Both modules need only
the Python standard library. Keep the CSV files beside the modules.
For your own data, call read_sessions("my_bouts.csv") on a UTF-8 CSV with
group_id,sequence headers. Use one row per bout, one character per call, and
the same coding scheme across sessions. Keep repeated bouts. Missing profile
coordinates represent zero counts. A session with no eligible runs has an
empty phee_repeat profile; check eligibility before interpreting distances.

Marmosets
Wewhare, N., Burkart, J. M. & Wierucka, K. Sequence-level vocal convergence
in common marmosets. https://doi.org/10.1016/j.isci.2026.118484
Archive: https://doi.org/10.5281/zenodo.24377091
Code (MIT, see LICENSE-CODE):
https://github.com/Nakul-wewhare/Marmoset-phee-sequence-accodomation/blob/a557156ffc628cf80223ded3501c94dfb69b7d4b/code/script_3_sequence_spaces.ipynb
Data (CC BY 4.0, see LICENSE-DATA and https://creativecommons.org/licenses/by/4.0/):
https://github.com/Nakul-wewhare/Marmoset-phee-sequence-accodomation/blob/a557156ffc628cf80223ded3501c94dfb69b7d4b/data/sequence/session_order_107.csv

marmoset.csv expands sequences_json for groups 0, 1, 74 and 90, omitting
all other columns except group_id. The first two groups are examples; the
other two anchor the maximum between-session similarity in the original
107-session matrix. This is a teaching subset, not a representative sample.
Code changes: sparse dictionaries instead of dense arrays, Python arithmetic
instead of NumPy. The bigram and phee-run denominators retain the original
0.001 guard. Local alignment uses +2/-1/-1 and the natural log of combined
length. Distance is maximum between-session similarity minus similarity;
do not compare distances calculated in separate sets of sessions.

Parrots
Arjun Mandyam Dhati, Nakul Wewhare, Neeraj S. Devasthale, Saranya Sundar,
Anand Krishnan & Nihar Parulekar (2026). Code and data for the article
"Vocal sequences of diverse parrots suggest an important role for note
repetition", v2. https://doi.org/10.5281/zenodo.24635572
Preprint: https://doi.org/10.1101/2025.10.24.684295
The parrot data and adapted analysis functions are CC BY 4.0:
https://creativecommons.org/licenses/by/4.0/
The MIT notice in LICENSE-CODE applies to the marmoset code.

alexandrine.csv: extracted from parrot_pipeline/data/Alexandrine in the
v2 Zenodo archive. Each "break" delimits one sequence; q marks a silent
interval. Kept the case and order of symbols and converted to one row per
sequence. The five group labels identify these sources:
  observed  sequences_analysed.csv (all 268 sequences; omit header row1)
  random    model_random.csv       (independent draws)
  markov    model_fomp.csv         (first-order Markov)
  renewal   model_renewal.csv      (note repetitions and switches)
  hmm       model_hmm.csv          (hidden Markov)
For each model we took the first 1,000 sequences using only the observed
alphabet (a c d e f g m q s). Eight of the first 1,008 HMM sequences contained
a literal row1 token and were omitted. These are simulations, not observations.
The source dataset is unchanged. Do not pool the five groups.

parrot_tools.py adapts run_analyses.py: transition_matrix,
calculate_cooccurrence_probabilities, ngram_distribution, ngram_distance,
run_length_curves, model_curve_on_real_x and sse_per_note. The examples
use strings, sparse counts and standard-library arithmetic. Complete windows
only for co-occurrence. Missing n-grams take the original value 1e-5 in
distance calculations. Run counts are scaled by their maximum. The model
curve is linearly interpolated at observed run lengths, with constant endpoint
values outside its range. Absent model notes return None.

Unlike the full archive, this example includes every symbol of every
selected sequence, including initial singletons and the first simulated
symbol in each group. It does not average ten simulation blocks, calculate
uncertainty, apply a note-frequency threshold or fit models. It illustrates
the metrics; use the full archive to reproduce figures or tables.
