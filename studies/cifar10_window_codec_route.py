"""Causal token-axis model with fixed selective lookup of original-byte taps."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import cifar10_real_byte_history as history
import cifar10_window_codecs as codecs


ABOVE = len(history.RAW_LAGS)+2


def dependency_terms(left, green):
    """Store public indices for the two short modular sums giving one raw byte."""
    chains = {}
    routes = {}
    maximum = 0
    for cut in range(codecs.WINDOW,codecs.GRID):
        for i,link in enumerate(left[cut]):
            chains[i] = [i] if link<0 else [i,*chains[int(link)]]
        for i,g in enumerate(green[cut]):
            indices = chains[i] if g<0 else chains[i]+chains[int(g)]
            routes[cut,i] = indices
            maximum = max(maximum,len(indices))
    terms = np.full((codecs.GRID,codecs.OLD,maximum),-1,dtype=np.int16)
    for (cut,i),values in routes.items():
        terms[cut,i,:len(values)] = values
    return torch.from_numpy(terms)


class TokenReadout(nn.Module):
    """Use one learned embedding per received token and recover only selected taps."""

    def __init__(self, arm, codec, dependencies):
        super().__init__()
        self.arm = arm
        self.core = history.ByteHistory()
        words = {i:bytes([i]) for i in range(256)}
        if codec is not None:
            words.update(codec.words)
        largest = max(map(len,words.values()))
        alphabet = codecs.PAD+1
        width = np.zeros(alphabet,dtype=np.int64)
        values = np.zeros((alphabet,largest),dtype=np.int64)
        rep = np.full(alphabet,history.MASK,dtype=np.int64)
        for token,word in words.items():
            width[token] = len(word)
            values[token,:len(word)] = np.frombuffer(word,dtype=np.uint8)
            rep[token] = (sum(word)+len(word)//2)//len(word)
        if arm=="vq":
            start = codecs.vq.CODE_FIRST
            rep[start:start+len(codec.book)] = (codec.book.astype(np.int64).sum(1)+codecs.BLOCK//2)//codecs.BLOCK
            self.register_buffer("book",torch.from_numpy(codec.book.astype(np.int64)),persistent=False)
        if arm=="diff":
            self.register_buffer("terms",dependency_terms(*dependencies),persistent=False)
        for name,values in (("width",width),("word_values",values),("representative",rep)):
            self.register_buffer(name,torch.from_numpy(values),persistent=False)

    def at(self, ids, ends, positions):
        owners = torch.searchsorted(ends.contiguous(),positions.contiguous(),right=True).clamp_max(ids.shape[1]-1)
        owners_end = ends.gather(1,owners)
        token = ids.gather(1,owners)
        offset = (positions-owners_end+self.width[token]).clamp(0,self.word_values.shape[1]-1)
        return self.word_values[token,offset],token,owners

    def tap_values(self, ids, cuts, window=codecs.WINDOW):
        cuts = cuts.to(torch.int64)
        relative = self.core.taps[cuts]-(cuts-window)[:,None]
        wanted = (relative>=0)&(relative<window)
        positions = relative.clamp(0,window-1)
        if self.arm=="raw" or window==codecs.OLD:
            return ids.gather(1,positions).masked_fill(~wanted,history.MASK)
        ends = self.width[ids].cumsum(1)
        result,_,owners = self.at(ids,ends,positions)
        older = wanted&(relative<codecs.OLD)
        if self.arm=="diff":
            sample,tap = torch.where(older)
            if len(sample):
                dependencies = self.terms[cuts[sample],positions[sample,tap]].to(torch.int64)
                valid = dependencies>=0
                contributions,_,_ = self.at(ids[sample],ends[sample],dependencies.clamp_min(0))
                result[sample,tap] = (contributions.masked_fill(~valid,0).sum(1) % 256)
        else:
            code_token = (ids>=codecs.vq.CODE_FIRST)&(ids<codecs.vq.RESIDUAL_FIRST)
            stream_number = torch.arange(ids.shape[1],device=ids.device)[None,:]
            code_indices = torch.where(code_token,stream_number,0).cummax(1).values
            previous_code = ids.gather(1,code_indices.gather(1,owners))
            index = (previous_code-codecs.vq.CODE_FIRST).clamp(0,len(self.book)-1)
            block_offset = (positions+(cuts-window)[:,None])%codecs.BLOCK
            value = self.book[index,block_offset]
            result = (result+torch.where(older,value,0))%256
        return result.masked_fill(~wanted,history.MASK)

    def forward(self, ids, cuts, window=codecs.WINDOW, drop_above=False):
        taps = self.tap_values(ids,cuts,window)
        if drop_above:
            cross = cuts-self.core.taps[cuts,ABOVE]==186
            taps[cross,ABOVE] = history.MASK
        core = self.core
        valid = ids!=codecs.PAD
        embeddings = core.byte(self.representative[ids]).masked_fill(~valid[:,:,None],0.)
        span = self.width[ids]
        position = (span.cumsum(1)-span.sign()).clamp(0,window-1)+(cuts-window)[:,None]
        coordinate = core.channel[cuts]*16+core.row[cuts]//8*4+core.column[cuts]//8
        tapped = core.byte(taps).flatten(1)
        query = F.gelu(core.query(torch.cat((tapped,core.coordinate(coordinate)),dim=1)))
        key = core.attention(query)[:,:,None].contiguous()
        weight = torch.bmm(embeddings,key).squeeze(2)*.25
        lag = (core.row[cuts,None]-core.row[position]).clamp(0,32)
        channel = (core.channel[cuts,None]-core.channel[position])%3
        bias = core.row_bias(lag).squeeze(2)+core.channel_bias(channel).squeeze(2)
        weight = (weight+bias).masked_fill(~valid,torch.finfo(weight.dtype).min).softmax(1).masked_fill(~valid,0.)
        memory = torch.bmm(weight[:,None,:],embeddings).squeeze(1)
        hidden = F.gelu(core.combine(torch.cat((query,memory),dim=1)))
        values = taps[:,history.BYTE_EXPERTS]
        laplace = -(core.levels[None,None,:]-values[:,:,None]).abs()/core.scales[None,:,None]
        distributions = torch.cat((core.category(hidden).log_softmax(-1)[:,None,:],laplace.log_softmax(-1)),dim=1)
        unavailable = F.pad(values==history.MASK,(1,0),value=False)
        mixing = core.mixture(hidden).masked_fill(unavailable,-torch.inf).log_softmax(1)
        return (distributions+mixing[:,:,None]).logsumexp(1)


def new_model(arm,seed,codec,dependencies):
    torch.manual_seed(seed)
    return TokenReadout(arm,codec,dependencies)
