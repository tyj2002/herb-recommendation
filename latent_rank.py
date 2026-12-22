"""Learn a low-rank logistic herb predictor with a prescription co-occurrence initialization."""
from recommend import np, unit_rows


def design(binary, first, names):
    size = binary.sum(axis=1, keepdims=True)
    lead = np.zeros_like(binary)
    lead[np.arange(len(first)), first] = 1
    length = np.log(size)
    return np.concatenate([binary / np.sqrt(size), 0.4 * lead, 0.5 * unit_rows(binary @ names),
                           length, (size == 1).astype(np.float32)], axis=1)


def logits_to_prob(logits):
    return 1 / (1 + np.exp(np.clip(-logits, -35, 35)))


def fit_logistic(x, first, q, qfirst, names, index, truth, seed=1205):
    inputs = design(x, first, names)
    queries = design(q, qfirst, names)
    n, herbs = truth.shape
    # A target of 5/(5+L) is bounded by one and has the same optimal Top-5 as F1 utility.
    target = truth * 0.5
    positive = (target > 0).astype(np.float32)
    normalized = positive / np.sqrt(positive.sum(axis=1,keepdims=True))
    norm = np.sqrt((normalized**2).sum(axis=0) + 3)
    normalized /= norm
    shape = normalized.T @ normalized
    eig, vec = np.linalg.eigh(shape)
    rank = 80
    rng = np.random.default_rng(seed)
    drug = (vec[:,-rank:] * np.sqrt(eig[-rank:]) * 1.8).T.copy()
    bias = np.log((target.sum(axis=0) + 0.1) / (n - target.sum(axis=0) + 0.1))
    encoder = rng.normal(0,0.023,(inputs.shape[1],rank)).astype(np.float32)
    params = [encoder, drug, bias]
    mean = [np.zeros_like(p) for p in params]
    variance = [np.zeros_like(p) for p in params]
    iteration = 0
    epochs = {}
    for epoch in range(1, 9):
        order = rng.permutation(n)
        for begin in range(0,n,384):
            examples = order[begin:begin+384]
            batch = inputs[index[examples]]
            hidden = batch @ encoder
            error = (logits_to_prob(hidden @ drug + bias) - target[examples]) / len(examples)
            grads = [batch.T @ (error @ drug.T), hidden.T @ error, error.sum(axis=0)]
            iteration += 1
            step = 0.003 * np.sqrt(1-0.999**iteration) / (1-0.9**iteration)
            for p,g,m,v in zip(params,grads,mean,variance):
                m *= 0.9
                m += 0.1*g
                v *= 0.999
                v += 0.001*g*g
                p -= step * m / (np.sqrt(v) + 1e-8)
        if epoch == 8:
            epochs[epoch] = 2 * logits_to_prob((queries @ encoder) @ drug + bias)
    return epochs
