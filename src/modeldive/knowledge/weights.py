"""Knowledge entries for the Weights, Health and Compare tabs."""

from ..core.knowledge import Entry, Reading

ENTRIES = [
    # -- weights tab ---------------------------------------------------------------
    Entry(
        id="feature.weights",
        title="Weights",
        what="A browser for every tensor in the model, organised as a tree that follows the tensor "
        "names, with a detailed view of whichever one you select.",
        meaning="Folders are parts of the network and show how many parameters they contain; leaves "
        "are tensors and show their shape. Type in the filter to search by name.",
        why="It is the place to answer questions about one specific layer: what its values look like, "
        "whether it has structure, and how much of its capacity it uses.",
        related=("concept.tensor", "concept.distribution", "chart.heatmap", "concept.spectrum"),
    ),
    Entry(
        id="concept.distribution",
        title="Distribution",
        what="Summary statistics and a histogram of all the values in the selected tensor.",
        meaning="A healthy trained weight matrix is usually bell-shaped, centred on zero, with tails "
        "somewhat heavier than a normal curve. Normalisation weights sit near one instead, and biases "
        "can look like anything.",
        why="It is the fastest way to spot a layer that is broken (all zeros, NaN, huge values) or "
        "unusual (pruned, clipped, quantised to a few levels).",
        how="Computed in two streaming passes over the memory-mapped tensor, so it is exact even for "
        "tensors larger than RAM. NaN and Inf values are counted separately and left out.",
        related=("metric.mean", "metric.std", "metric.kurtosis", "chart.histogram", "concept.nan_inf"),
    ),
    Entry(
        id="metric.mean",
        title="Mean",
        what="The average of all values in the tensor.",
        meaning="Weight matrices normally average very close to zero. A mean that is large relative "
        "to the standard deviation means the whole tensor is shifted, which is expected for "
        "normalisation scales (near 1) and some biases but unusual elsewhere.",
        why="A drifted mean in a weight matrix can indicate a training problem or an encoding mistake "
        "when the file was converted.",
        related=("metric.std", "concept.distribution"),
    ),
    Entry(
        id="metric.std",
        title="Standard deviation",
        what="How spread out the values are around the mean.",
        meaning="There is no universally right value, because it depends on layer size and "
        "initialisation. What matters is consistency: layers of the same type should have similar "
        "spreads, so an outlier is worth a look.",
        why="It is the single best number for the scale of a layer. Collapsed (near zero) or exploded "
        "spreads are the classic signatures of dead or unstable layers.",
        related=("chart.std_by_tensor", "metric.mean", "metric.l2_norm"),
    ),
    Entry(
        id="metric.min_max",
        title="Min and max",
        what="The smallest and largest values in the tensor.",
        meaning="Compare them with the standard deviation. Extremes many tens of standard deviations "
        "out mean a few outlier weights; extremes that are suspiciously round or symmetric (exactly "
        "-1 and 1, say) suggest clipping.",
        why="Outliers matter disproportionately: they dominate a layer's output and are what "
        "quantisation handles worst.",
        related=("metric.kurtosis", "metric.quantiles"),
    ),
    Entry(
        id="metric.zeros",
        title="Zeros",
        what="The share of values that are exactly zero.",
        meaning="Hover the tile for the exact count.",
        why="Exact zeros almost never arise from ordinary training, so their presence tells you "
        "something was done to the tensor: pruning, masking, padding or a layer that never trained.",
        readings=(
            Reading(1e-12, "No exact zeros, which is normal for a trained dense layer."),
            Reading(0.05, "A few exact zeros: usually padding rows or an unused embedding entry."),
            Reading(0.5, "Noticeably sparse. The tensor may have been pruned or partly masked."),
            Reading(1, "Mostly zeros: heavily pruned, or a largely unused tensor."),
            Reading(None, "Entirely zeros. This tensor contributes nothing, or was never initialised."),
        ),
        related=("concept.health_findings",),
    ),
    Entry(
        id="metric.l2_norm",
        title="L2 norm",
        what="The overall magnitude of the tensor: the square root of the sum of all squared values. "
        "For a matrix this is the same as the Frobenius norm.",
        meaning="It grows with both the size of the values and the number of them, so compare it only "
        "between tensors of the same shape.",
        why="It is the natural yardstick for change: fine-tuning and weight decay are both described "
        "in terms of how far the norm moves.",
        related=("metric.std", "metric.relative_change", "metric.spectral_norm"),
    ),
    Entry(
        id="metric.kurtosis",
        title="Excess kurtosis",
        what="A measure of how heavy the tails of the distribution are compared with a normal curve, "
        "which scores zero.",
        meaning="Higher means more of the tensor's energy is carried by rare, large weights.",
        why="Heavy tails are a sign of learned structure rather than noise, and they are also what makes "
        "a layer hard to quantise, since a few large values stretch the range the bits must cover.",
        how="The fourth standardised moment minus three.",
        readings=(
            Reading(
                -0.5,
                "Lighter tails than a normal curve: values are bounded or close to uniform. "
                "Typical of freshly initialised or clipped weights.",
            ),
            Reading(1, "Close to a normal distribution, like random initialisation."),
            Reading(10, "Moderately heavy tails. Typical of a trained weight matrix."),
            Reading(
                None,
                "Very heavy tails: a small number of outlier weights dominate. Check the "
                "min and max, and expect this layer to be sensitive to quantisation.",
            ),
        ),
        related=("metric.min_max", "chart.histogram", "metric.alpha"),
    ),
    Entry(
        id="chart.histogram",
        title="Histogram",
        what="The range of values split into 96 equal bins, with the height of each bar showing how "
        "many values fall in it.",
        meaning="Look at the shape: a single smooth bell is normal; a spike at zero means sparsity; "
        "several separate spikes mean the values are quantised to a few levels; a wall at either end "
        "means clipping. Switch on the log scale to see the tails, which are invisible otherwise.",
        why="Summary numbers can hide these patterns. Two tensors with the same mean and standard "
        "deviation can have completely different shapes.",
        related=("concept.distribution", "metric.kurtosis", "metric.quantiles"),
    ),
    Entry(
        id="metric.quantiles",
        title="Median and central range",
        what="The middle value of the tensor, and the range that contains the central 98% of values.",
        meaning="Compare the central range with the min and max. If the extremes are far outside it, "
        "the histogram's axis is being stretched by a handful of outliers.",
        why="Unlike the min and max, these are not affected by a few extreme weights, so they describe "
        "where the bulk of the tensor really is.",
        how="Read off a 1,920-bin histogram, so they are accurate to about 0.05% of the value range.",
        related=("metric.min_max", "chart.histogram"),
    ),
    Entry(
        id="concept.nan_inf",
        title="NaN and Inf values",
        what="Values that are not real numbers: NaN ('not a number') and positive or negative infinity.",
        meaning="Any at all is a defect. A single NaN in a weight spreads to every output that "
        "depends on it, so the model will produce garbage.",
        why="They are the usual result of training that diverged or of a faulty conversion, and "
        "finding which tensor holds them is the first step in working out what went wrong.",
        related=("feature.health", "concept.health_findings"),
    ),
    Entry(
        id="chart.heatmap",
        title="Heatmap",
        what="The tensor drawn as a picture: rows are its first dimension, columns everything else "
        "flattened.",
        meaning="Small tensors show every value, blue for negative and red for positive. Larger ones "
        "are reduced to blocks coloured by average magnitude, so darker means larger weights. Bright "
        "horizontal or vertical bands are rows or columns (neurons, or input features) that the "
        "layer leans on heavily; a blank band is one it ignores.",
        why="Structure that no summary statistic captures shows up at a glance: dead neurons, dominant "
        "features, block patterns left by pruning, or the grid of a convolution.",
        how="Blocks show the mean absolute value because the plain mean of signed weights cancels to "
        "almost nothing. Hover any cell for its value and position.",
        related=("concept.distribution", "concept.spectrum"),
    ),
    Entry(
        id="chart.surface3d",
        title="3D surface",
        what="The same picture as the heatmap, drawn as a landscape: rows and columns form the floor and "
        "each weight's value is the height.",
        meaning="Drag to rotate, scroll to zoom, hover for exact values. For a small tensor the height is "
        "the signed value, so the surface dips below zero. For a large one it is the average magnitude of "
        "each block, so ridges are rows or columns of large weights and flat plains are small ones. "
        "Isolated spikes are outliers.",
        why="Height shows differences in size that are hard to judge from colour alone, and rotating "
        "the surface makes ridges and outliers stand out.",
        how="It uses the same reduced grid as the heatmap, at most 128 by 128 points, drawn with Plotly.",
        related=("chart.heatmap", "metric.min_max", "feature.map"),
        links=(("Plotly", "https://github.com/plotly/plotly.js"),),
    ),
    Entry(
        id="chart.embedding_space",
        title="Embedding space",
        what="Every row of the matrix drawn as a point in three dimensions, placed so that rows with "
        "similar values land near each other. For an embedding table each point is one token, so this "
        "is the model's own map of its vocabulary.",
        meaning="Drag to rotate and scroll to zoom. Clusters are tokens the model treats alike: numbers, "
        "names, word endings, tokens of one language. Colour shows each row's length (its norm), which "
        "for token embeddings tends to separate common tokens from rare ones. Use the search box to "
        "find a token, and click any point to list its nearest neighbours. Distances in the picture are "
        "approximate: the real space has hundreds of dimensions and three cannot hold it all.",
        why="It shows what a model has learned about the relations between its tokens before any layer "
        "runs, and makes oddities visible: unused tokens piled in one spot, or a group set apart from "
        "everything else.",
        how="PCA picks the three directions along which the rows vary most, and reports how much of the "
        "total variation they capture; it is exact and fast. UMAP, if installed, instead tries to keep "
        "each point's neighbours near it, which reveals clusters PCA flattens but distorts large "
        "distances. Neighbours are always computed by cosine similarity in the full space, not in the "
        "picture. At most 40,000 evenly spaced rows are drawn.",
        related=("concept.tokens", "chart.heatmap", "concept.spectrum", "technique.tied_embeddings"),
        links=(
            (
                "UMAP: Uniform Manifold Approximation and Projection (2018)",
                "https://arxiv.org/abs/1802.03426",
            ),
            ("umap-learn", "https://github.com/lmcinnes/umap"),
        ),
    ),
    Entry(
        id="concept.row_meaning",
        title="What a row means",
        what="An interpretation of one row of a matrix in terms of the model's own tokens, worked out from "
        "the token embedding table.",
        meaning="It depends on what the row is. A row of the embedding table is simply a token. A row as "
        "long as a token embedding is a direction in the model's working space: the tokens listed are "
        "those whose embeddings point most nearly the same way, and most nearly the opposite way. A row "
        "that is one of as many rows as an embedding has numbers is a single dimension of that space: "
        "the tokens listed are those with the largest and smallest values in that dimension. Coherent "
        "lists (all numbers, all place names, one language) suggest the row has a recognisable role; "
        "mixed lists mean it has none that tokens can describe.",
        why="Rows of a weight matrix are just numbers until they are tied to something the model reads "
        "or writes. Tokens are the one vocabulary every part of a language model shares, so they are "
        "the natural yardstick.",
        how="This is an approximation. It treats every layer as if it worked in the same space as the "
        "token embeddings, which holds only roughly and is weakest in the middle of the model. Scores "
        "for a direction are cosine similarities; scores for a dimension are the raw embedding values. "
        "If the model has no readable vocabulary, or the row's size matches nothing, no meaning is given.",
        related=(
            "chart.embedding_space",
            "concept.vocabulary",
            "concept.logit_lens",
            "concept.tokens",
            "technique.residual",
        ),
    ),
    Entry(
        id="concept.vocabulary",
        title="Vocabulary (tokenizer files)",
        what="The list that gives every token number its piece of text. It is stored apart from the weights: "
        "in tokenizer.json (or vocab.txt, or a SentencePiece file) beside a Hugging Face or MLX model, and "
        "inside the file itself for GGUF.",
        meaning="The weights only ever deal in token numbers. Without the vocabulary a model's shapes, "
        "statistics, spectra, experts and graph can all still be studied, but nothing can be shown as words: "
        "rows of the embedding table have no names, a row's meaning cannot be given, and text cannot be run "
        "through the model. ModelDive says so when the file is missing, when it is damaged (a download that "
        "stopped partway leaves a file that ends mid-sentence), or when it lists far fewer tokens than the "
        "model has.",
        why="A broken tokenizer is easy to miss and its symptoms mislead: predictions that are all empty, or "
        "a raw parsing error. Naming the cause saves hunting for a fault in the model itself.",
        how="The lasting fix is to download the tokenizer files again from the model's page. Meanwhile the "
        "vocabulary can be taken from another copy of the same model: a GGUF of it, another folder with a "
        "working tokenizer, or a tokenizer.json on its own. ModelDive checks that the number of tokens "
        "matches a table in the model before accepting it, and remembers the choice for next time. A "
        "vocabulary of the right size from a different model would be accepted and would name every row "
        "wrongly, so use a copy of the very same model.",
        related=("concept.tokens", "concept.row_meaning", "feature.live"),
    ),
    # -- spectrum ----------------------------------------------------------------------
    Entry(
        id="concept.spectrum",
        title="Spectrum",
        what="An analysis of the weight matrix through its singular values, which measure how strongly "
        "it stretches its input along each independent direction.",
        meaning="A matrix that spreads its strength evenly over all directions looks random. One that "
        "concentrates it in a few has learned low-dimensional structure. The tiles summarise that "
        "concentration in different ways.",
        why="This looks at what a layer does rather than what its individual numbers are. It can "
        "suggest how well trained a layer is and how compressible it would be, using nothing but the "
        "weights.",
        how="Tensors with more than two dimensions (such as convolutions) are flattened to a matrix "
        "first. Very wide or tall matrices are decomposed through their smaller Gram matrix.",
        related=(
            "chart.singular_values",
            "metric.stable_rank",
            "metric.effective_rank",
            "metric.alpha",
            "tool.weightwatcher",
        ),
    ),
    Entry(
        id="chart.singular_values",
        title="Singular values",
        what="Every singular value of the matrix, sorted from largest to smallest, on log scales.",
        meaning="A flat line that falls off only at the end means all directions matter about equally, "
        "as in a random matrix. A steep early drop means a few directions dominate. A cliff at the "
        "far right means the matrix is not full rank.",
        why="The shape of this curve is what every other number in the Spectrum section summarises.",
        related=("concept.spectrum", "metric.rank_90", "metric.condition_number"),
    ),
    Entry(
        id="metric.stable_rank",
        title="Stable rank",
        what="A smooth estimate of how many directions the matrix meaningfully uses, weighted towards "
        "the strongest ones.",
        meaning="It ranges from 1 (a single direction does everything) up to the full rank. Values "
        "far below the full rank mean the layer's effect is dominated by a few strong directions.",
        why="Unlike the exact rank it is not thrown off by tiny singular values, which makes it a "
        "reliable way to compare layers.",
        how="The squared Frobenius norm divided by the squared spectral norm.",
        related=("metric.effective_rank", "metric.spectral_norm", "metric.rank_90"),
    ),
    Entry(
        id="metric.effective_rank",
        title="Effective rank",
        what="Another estimate of how many directions the matrix uses, this one counting them by how "
        "evenly the singular values are spread.",
        meaning="It equals the full rank when all singular values are equal and falls towards 1 as they "
        "become unequal. It is usually much higher than the stable rank, because it gives weight to the "
        "many medium-sized directions the stable rank ignores.",
        why="Read together with the stable rank: a large gap between the two means a few very strong "
        "directions sitting on top of a broad base of weaker ones.",
        how="The exponential of the entropy of the normalised singular values.",
        related=("metric.stable_rank", "metric.rank_90"),
    ),
    Entry(
        id="metric.rank_90",
        title="Rank for 90% energy",
        what="How many of the strongest directions are needed to capture 90% of the matrix's total "
        "energy (its squared Frobenius norm), out of the full rank.",
        meaning="This is a direct estimate of compressibility: a low-rank approximation with this many "
        "components would keep 90% of the energy.",
        why="It indicates how much a layer could be shrunk by low-rank factorisation, and how much "
        "room a LoRA-style adapter of a given rank has to work with.",
        readings=(
            Reading(
                0.1,
                "Highly concentrated: under a tenth of the directions carry 90% of the energy. "
                "Strongly compressible.",
            ),
            Reading(0.4, "Fairly concentrated. A low-rank approximation would work reasonably well."),
            Reading(0.7, "Spread out. Typical of a dense, well-used layer."),
            Reading(None, "Nearly flat spectrum, close to a random matrix. Not compressible by rank."),
        ),
        related=("metric.stable_rank", "chart.singular_values"),
    ),
    Entry(
        id="metric.spectral_norm",
        title="Spectral norm",
        what="The largest singular value: the most the matrix can amplify any input.",
        meaning="A layer with spectral norm 17 can make some input 17 times larger. Compare across "
        "layers of the same type rather than reading the number in isolation.",
        why="Large spectral norms multiplied through many layers are what make a network unstable or "
        "sensitive to small input changes.",
        related=("metric.condition_number", "metric.l2_norm", "metric.stable_rank"),
    ),
    Entry(
        id="metric.condition_number",
        title="Condition number",
        what="The ratio between the largest and smallest meaningful singular values.",
        meaning="It measures how unevenly the matrix treats different input directions.",
        why="An ill-conditioned layer nearly erases some directions of its input, which signals "
        "redundancy and makes the layer numerically fragile under low precision.",
        readings=(
            Reading(1e3, "Well conditioned: every direction is passed through at a comparable strength."),
            Reading(
                1e6,
                "Moderately conditioned. Some directions are strongly attenuated; normal for trained layers.",
            ),
            Reading(
                None,
                "Ill-conditioned: some directions are almost erased. The matrix is close to rank-deficient.",
            ),
        ),
        related=("metric.spectral_norm", "chart.singular_values"),
    ),
    Entry(
        id="metric.alpha",
        title="Power-law alpha",
        what="The exponent of a power law fitted to the tail of the matrix's eigenvalue distribution. "
        "It measures how heavy-tailed the spectrum is.",
        meaning="Lower means a heavier tail: more of the layer's strength in a few directions. Hover "
        "the tile for the fit quality; a KS distance above about 0.1 means the power law fits poorly "
        "and the number should not be trusted.",
        why="Research behind the WeightWatcher tool found that this exponent, measured without any "
        "data, tracks how well a layer has been trained. It is a heuristic and works best as a way of "
        "comparing layers or models, not as an absolute score.",
        how="Fitted by maximum likelihood to the eigenvalues of the correlation matrix, choosing the "
        "start of the tail that minimises the Kolmogorov-Smirnov distance. This is an independent "
        "implementation, so values can differ slightly from the weightwatcher package.",
        readings=(
            Reading(
                2,
                "Below 2: a very heavy tail. In WeightWatcher's reading this suggests the layer "
                "is over-fitted or dominated by a few directions.",
            ),
            Reading(6, "Between 2 and 6: the range associated with well-trained layers."),
            Reading(
                None,
                "Above 6: a light tail, close to random. Suggests the layer is under-trained "
                "or has learned little structure.",
            ),
        ),
        related=("tool.weightwatcher", "concept.spectrum", "metric.kurtosis"),
        links=(
            (
                "Martin & Mahoney, Implicit Self-Regularization in Deep Neural Networks",
                "https://arxiv.org/abs/1810.01075",
            ),
        ),
    ),
    Entry(
        id="tool.weightwatcher",
        title="WeightWatcher",
        what="An open-source tool that assesses how well a network's layers are trained from their "
        "weights alone, using the theory of heavy-tailed self-regularisation.",
        meaning="ModelDive does not run WeightWatcher. Its Spectrum section implements the same "
        "power-law method independently, so results are comparable in spirit but not guaranteed "
        "identical.",
        why="It introduced the idea, used throughout the Spectrum section, that the shape of a layer's "
        "eigenvalue spectrum says something about training quality without needing test data.",
        related=("metric.alpha", "concept.spectrum"),
        links=(("WeightWatcher", "https://github.com/CalculatedContent/WeightWatcher"),),
    ),
    # -- map ---------------------------------------------------------------------------
    Entry(
        id="feature.map",
        title="Map",
        what="The whole model in one picture: every tensor drawn at once, instead of one at a time.",
        meaning="There are two layouts. The treemap arranges tensors by where they sit in the model and "
        "sizes them by the space they take. The layer grid lines the same kind of tensor up across "
        "layers. In both you choose what each tile shows: a small picture of the weights themselves, or a "
        "colour for one statistic.",
        why="Patterns that span the model are invisible when you look at tensors individually: which "
        "parts hold the parameters, how layers change with depth, and which one tensor does not look like "
        "its neighbours.",
        how="Building the map reads every tensor once, like the health scan, and keeps a 16 by 16 picture "
        "of each.",
        related=("chart.treemap", "chart.layer_grid", "chart.weight_picture", "concept.map_colour"),
    ),
    Entry(
        id="chart.treemap",
        title="Treemap",
        what="A rectangle for every tensor, nested inside rectangles for the modules that contain it. A "
        "tile's area is the space the tensor takes on disk.",
        meaning="The labelled strips are modules (a layer, an attention block); the gaps show deeper "
        "nesting. Big tiles are where the model's size goes: usually the embedding table and the "
        "feed-forward matrices. Tick 'Equal-size tiles' to give every tensor the same area, which makes "
        "small ones such as norms and biases visible.",
        why="It answers 'where is everything, and how big is it' at a glance, and makes it obvious when "
        "one module looks different from its repeats.",
        how="Laid out with the squarified treemap algorithm from the d3-hierarchy library.",
        related=("feature.map", "concept.module_breakdown", "chart.layer_grid"),
        links=(("d3-hierarchy", "https://github.com/d3/d3-hierarchy"),),
    ),
    Entry(
        id="chart.layer_grid",
        title="Layer grid",
        what="A grid with one row for each kind of tensor (the query projection, a norm weight, and so on) "
        "and one column for each layer, in order of depth.",
        meaning="Read along a row to see how one kind of tensor changes from the first layer to the "
        "last. Colour is scaled within each row, so a row always uses the full range: compare cells in "
        "the same row, not across rows. A smooth drift with depth is normal; a single cell that breaks "
        "the pattern is the thing to click on.",
        why="Depth is the most informative axis of a deep network. Early, middle and late layers do "
        "different jobs, and that shows up as trends here that no single-tensor view can reveal.",
        how="Tensors are matched across layers by name, with the layer number ignored. Tensors that are "
        "not part of a repeated layer, such as embeddings, appear only in the treemap.",
        related=("feature.map", "chart.std_by_tensor", "chart.treemap"),
    ),
    Entry(
        id="chart.weight_picture",
        title="Weight picture",
        what="A thumbnail of the tensor itself: its values reduced to a 16 by 16 grid, where each cell is "
        "the average magnitude of the weights in that region.",
        meaning="Darker means larger weights. Each picture is stretched over its own range, from its "
        "smallest cell to its largest, so it shows the pattern inside a tensor, not how big it is "
        "overall, and even faint structure is drawn at full contrast. Stripes are rows or columns the "
        "layer relies on; a uniform tile has no visible structure at this resolution; a blank tile is "
        "all zeros.",
        why="It is the closest thing to seeing all the weights at once. Texture that repeats across "
        "layers, or one tile that looks unlike its neighbours, stands out immediately.",
        how="For the full-resolution version of any tile, click it and look at its heatmap.",
        related=("chart.heatmap", "feature.map", "concept.map_colour"),
    ),
    Entry(
        id="concept.map_colour",
        title="Colouring by a statistic",
        what="Each tile is coloured by one number computed from its tensor: its standard deviation, mean "
        "magnitude, largest value, share of zeros or tail heaviness.",
        meaning="Darker is higher. The scale runs between the 2nd and 98th percentile of all tensors, so "
        "one extreme tensor cannot wash out the rest; the ends of the scale are shown under the map. "
        "Statistics that span orders of magnitude are coloured by their logarithm. Grey tiles have no "
        "value.",
        why="Switching statistic turns the same map into a different question: where are the large "
        "weights, which tensors are sparse, which have outliers.",
        related=("metric.std", "metric.zeros", "metric.kurtosis", "metric.min_max", "chart.weight_picture"),
    ),
    # -- experts -----------------------------------------------------------------------
    Entry(
        id="feature.experts",
        title="Experts",
        what="For mixture-of-experts models: how many experts each layer has, how much of the model they "
        "hold, and how they compare with one another.",
        meaning="In such a model each layer has several feed-forward blocks, the experts, and a router "
        "that sends every token to only a few of them. 'Parameters in experts' is usually most of the "
        "model; 'Active for one token' is the much smaller part that actually runs for any single token, "
        "which is why these models are cheaper to run than their size suggests.",
        why="The experts are where a mixture-of-experts model keeps most of what it knows. Seeing how "
        "different they are, and how the router divides work between them, is the starting point for "
        "understanding what each one is for.",
        how="Experts are found from tensor names and shapes: either one set of tensors per expert, or all "
        "experts stacked in one tensor. Nothing is run. To see which experts fire for your own text, use "
        "the Live tab.",
        related=("technique.moe", "chart.expert_grid", "chart.expert_similarity", "concept.router"),
    ),
    Entry(
        id="chart.expert_grid",
        title="Expert grid",
        what="Every expert in the model as one square: a row for each layer, a column for each expert, "
        "coloured by the measure you choose.",
        meaning="'How unlike the others' is one minus an expert's average similarity to the rest of its "
        "layer: darker squares are experts that do something of their own. 'Size of its weights' shows "
        "experts that are much larger or smaller than their neighbours. A row of even colour means the "
        "layer's experts are interchangeable by that measure; a single odd square is worth opening. The "
        "line below plots each layer's average similarity, so you can see where in the model experts "
        "specialise most.",
        why="A model can have hundreds of experts. This shows all of them at once and points to the "
        "unusual ones.",
        how="Similarity is the cosine similarity of the experts' weights, taken over all of an expert's "
        "matrices together. Expert numbers have no meaning across layers: expert 3 of one layer is "
        "unrelated to expert 3 of the next.",
        related=("feature.experts", "chart.expert_similarity", "metric.cosine"),
    ),
    Entry(
        id="chart.expert_similarity",
        title="Experts against each other",
        what="A square table for one layer: each cell is how similar two of its experts are, by the cosine "
        "similarity of their weights.",
        meaning="The diagonal is always 1, an expert compared with itself. Off the diagonal, values near "
        "0 mean two experts are unrelated, which is normal: experts start from different random weights "
        "and stay different. Clearly positive values mean two experts have learned overlapping things. "
        "A block of similar experts suggests redundancy, or experts that were initialised from one "
        "another.",
        why="It shows whether a layer's experts have truly specialised, and which ones could be merged "
        "or are duplicates.",
        related=("chart.expert_grid", "metric.cosine", "concept.router"),
    ),
    Entry(
        id="concept.router",
        title="Router",
        what="The small layer in a mixture-of-experts block that decides, for every token, which experts "
        "process it.",
        meaning="It gives each expert a score for the token; the few with the highest scores run, and "
        "their outputs are blended in proportion to those scores. In the Experts tab its rows are "
        "compared: experts whose router rows are similar get chosen for similar tokens. In the Live tab "
        "you see its actual choices: each row is a token, each column an expert, darker for a higher "
        "score. Switching an expert off forbids the router from choosing it, so tokens go to the "
        "next-best experts instead.",
        why="The router is how the model divides its work. Which tokens go to which expert is the most "
        "direct evidence of what an expert specialises in, and switching one off tests how much the "
        "model depends on it.",
        how="In the weights the router is a matrix with one row per expert. Live routing is read from the "
        "router's output while the model runs, which needs the PyTorch engine.",
        related=("technique.moe", "feature.experts", "concept.ablation", "feature.live"),
        links=(("Mixtral of Experts (2024)", "https://arxiv.org/abs/2401.04088"),),
    ),
    # -- health ------------------------------------------------------------------------
    Entry(
        id="feature.health",
        title="Health scan",
        what="A single pass over every tensor in the model that checks for values that should not be there.",
        meaning="'No problems found' means no tensor contains NaN or Inf, none is dead or constant, "
        "and none has extreme values. It does not mean the model is good, only that its weights are "
        "numerically sane.",
        why="Corrupt downloads, diverged training runs and bad conversions all leave marks in the "
        "weights. This finds them in seconds, without running the model.",
        how="Reads the whole model once, so the time taken scales with file size.",
        related=("concept.health_findings", "chart.std_by_tensor", "concept.nan_inf"),
    ),
    Entry(
        id="concept.health_findings",
        title="Findings",
        what="The list of tensors the scan flagged, most serious first. Click a name to open it.",
        meaning="Errors are NaN or Inf values, which break the model. Warnings are tensors that are "
        "all zeros, constant, or contain values above 10,000: these are suspicious but can be "
        "legitimate, since freshly added bias and padding tensors are often zero by design. Notes "
        "mark tensors that are more than half zeros.",
        why="It turns hundreds of tensors into a short list of the ones worth looking at.",
        related=("concept.nan_inf", "metric.zeros", "feature.health"),
    ),
    Entry(
        id="chart.std_by_tensor",
        title="Spread of each tensor",
        what="The standard deviation of every tensor, in the order they appear in the file, on a log "
        "scale. Each dot is one tensor; hover for its name and click to open it.",
        meaning="Layers repeat the same set of tensor types, so the dots form horizontal bands, one "
        "per type. Look for a dot far from its band, or a band that drifts steadily with depth.",
        why="It is a profile of the whole network on one chart. A single layer that has collapsed or "
        "blown up stands out immediately.",
        related=("metric.std", "feature.health"),
    ),
    # -- compare -----------------------------------------------------------------------
    Entry(
        id="feature.compare",
        title="Compare checkpoints",
        what="A tensor-by-tensor comparison of two open models, matched by tensor name.",
        meaning="Tensors with the same name and shape are measured for how much they differ. Tensors "
        "present in only one model, or with different shapes, are listed separately.",
        why="It shows exactly what fine-tuning, merging or further training changed: which layers "
        "moved, which were frozen, and what was added or removed.",
        how="Compare files of the same kind. Different formats name tensors differently, so a "
        "safetensors file and a GGUF of the same model share no names.",
        related=("metric.relative_change", "metric.cosine", "concept.structural_diff"),
    ),
    Entry(
        id="metric.relative_change",
        title="Relative change",
        what="How far a tensor moved between the two models, as a fraction of its original size.",
        meaning="Hover a row for the cosine similarity and largest single difference.",
        why="Dividing by the original size makes large and small tensors comparable, so the ranking "
        "shows which layers were genuinely altered the most.",
        how="The L2 norm of the difference divided by the L2 norm of the tensor in the first model.",
        readings=(
            Reading(1e-12, "Identical."),
            Reading(0.01, "Barely changed: under 1%. Consistent with rounding or a different precision."),
            Reading(0.1, "A light update, typical of fine-tuning."),
            Reading(1, "Substantially changed."),
            Reading(None, "Changed by more than its own size: effectively a different tensor."),
        ),
        related=("metric.cosine", "metric.max_abs_diff", "metric.l2_norm"),
    ),
    Entry(
        id="metric.cosine",
        title="Cosine similarity",
        what="Whether the two versions of a tensor point in the same direction, ignoring their overall "
        "scale. 1 is identical direction, 0 unrelated, -1 opposite.",
        meaning="High relative change with cosine near 1 means the tensor was mostly rescaled. A lower "
        "cosine means its content was actually rewritten.",
        why="It separates a change in size from a change in what the layer has learned.",
        readings=(
            Reading(0.9, "Substantially different in direction: the content was rewritten."),
            Reading(0.999, "Similar but clearly modified."),
            Reading(None, "Almost exactly the same direction."),
        ),
        related=("metric.relative_change",),
    ),
    Entry(
        id="metric.max_abs_diff",
        title="Largest single difference",
        what="The biggest change in any one value of the tensor.",
        meaning="A large maximum with a small relative change means the edit was concentrated in a few "
        "weights rather than spread across the tensor.",
        why="Targeted edits (model editing, patched rows of an embedding table) show up here even when "
        "the tensor as a whole barely moved.",
        related=("metric.relative_change",),
    ),
    Entry(
        id="concept.structural_diff",
        title="Structural differences",
        what="Tensors that could not be compared value by value: present in only one model, or with a "
        "different shape in each.",
        meaning="Extra tensors usually mean added components such as adapters or a new head. A changed "
        "shape, most often in the embedding table, usually means the vocabulary was resized.",
        why="These are changes to the architecture itself, which matter more than any change in values "
        "and would stop one model's weights loading into the other.",
        related=("feature.compare", "metric.tensors"),
    ),
]
