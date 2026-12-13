"""Shape-based work ledger and nearest complete optimizer-update accounting."""


LAYERS = ('input','body','head')


def convolution_terms(shapes, weights):
    """Return dense forward, input-gradient, and weight-gradient arithmetic."""
    if len(shapes)!=len(LAYERS) or len(weights)!=len(LAYERS):
        raise ValueError('Expected exactly three convolution shapes and kernels')
    terms = {}
    previous = None
    for name, (source, output), (out_channels, in_channels, kernel) in zip(LAYERS,shapes,weights):
        batch, channels, width = source
        if (output != [batch,out_channels,width] or channels!=in_channels
                or min(batch,channels,width,kernel,out_channels)<=0
                or (previous is not None and source!=previous)):
            raise ValueError(f'Unexpected {name} convolution shape: {source} -> {output}')
        forward = 2*batch*width*out_channels*in_channels*kernel
        terms[name] = {'forward':forward,'input_grad':forward,'weight_grad':forward}
        previous = output
    return terms


class CompleteBudget:
    def __init__(self, target):
        if target <= 0:
            raise ValueError('Budget must be positive')
        self.target = target
        self.total = 0
        self.steps = 0

    def fits_closer(self, work):
        # Exact ties retain the earlier checkpoint.
        if work<=0:
            raise ValueError('An optimizer update must have positive billed work')
        return abs(self.total+work-self.target)<abs(self.total-self.target)

    def commit(self, work):
        if not self.fits_closer(work):
            raise ValueError('Update would leave budget farther from the target')
        self.total += work
        self.steps += 1

    def check(self):
        if not self.steps or abs(self.total-self.target)>.05*self.target:
            raise ValueError(f'Unmatched budget: {self.total}')
