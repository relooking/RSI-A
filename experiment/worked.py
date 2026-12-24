"""Matched teaching sets, reconstruction with ordinal IDs, and supervised loss weights."""
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
import random

from .templates import EVAL_DERIVED, CONSOLIDATION_QA
from .world import derive_seed

PATHS = {"birth": ("born_in", "located_in", "mentor_birth_city"),
         "work": ("works_at", "headquartered_in", "mentor_employer")}
N = 40


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def fact(rel, s, o):
    return {"mentor": f"{s}'s mentor is {o}.", "born_in": f"{s} was born in {o}.",
            "works_at": f"{s} works at {o}."}[rel]


def cases(view, world_seed):
    """Reconstruct a split on the supplied names. Use bank.csv for the historical split."""
    def perm(values, *key):
        return sorted(values, key=lambda x: (derive_seed(world_seed, *key, x), x))

    subjects = perm(view.people, "procedure-role-split")
    groups = [set(subjects[:200]), set(subjects[200:])]
    panel = []
    for rel, (attr, geo, prefix) in PATHS.items():
        by_object = [defaultdict(list), defaultdict(list)]
        for side, people in enumerate(groups):
            for s in sorted(people):
                m = view.mentor.get(s)
                if m in people:
                    by_object[side][view.relation_map(attr)[m]].append(s)
        # Sample shared answers before either history. Use round-robin over final entities.
        by_final = defaultdict(list)
        for obj in sorted(by_object[0].keys() & by_object[1].keys()):
            left, right = [perm(rows[obj], "path", rel, obj) for rows in by_object]
            for a, b in zip(left, right):
                by_final[view.relation_map(geo)[obj]].append((a, b, obj))
        pairs = []
        bins = [perm(rows, "pair", rel) for _, rows in sorted(by_final.items())]
        while any(bins):
            for bucket in bins:
                if bucket:
                    pairs.append(bucket.pop())
        check(len(pairs) >= N, f"insufficient paired paths for {rel}")
        for a, b, obj in pairs[:N]:
            for split, s in (("train", a), ("held", b)):
                m = view.mentor[s]
                bare = EVAL_DERIVED[prefix][0].format(s=s)
                options = [x for x in sorted(groups[split == "held"]) if x not in (m,s)
                           and view.mentor.get(x) not in (None,m) and view.relation_map(attr)[x] != obj]
                d1,d2 = perm(options, "distractors", s,rel)[:2]
                premises = [fact("mentor",s,m),fact(attr,m,obj),
                            fact("mentor",d1,view.mentor[d1]),fact(attr,d2,view.relation_map(attr)[d2])]
                row = dict(id=rel+"/"+s, split=split, rel=rel, s=s, mentor=m, middle=obj,
                           final=view.relation_map(geo)[obj], own=view.relation_map(attr)[s],
                           bare=bare, supplied="\n".join(perm(premises,"packet",rel,s))+"\n"+bare,
                           facts=[["mentor",s],[attr,m],[geo,obj]])
                if split == "train":
                    row["questions"] = [t.split(" {o}")[0].format(s=s) for t in CONSOLIDATION_QA[prefix]]
                    row["C"] = obj
                    row["T"] = fact("mentor",s,m)+" "+fact(attr,m,obj)+" Answer: "+obj+"."
                panel.append(row)
    return sorted(panel,key=lambda r:r["id"])


def segments(row, form):
    s, mentor, obj = row["s"], row["mentor"], row["middle"]
    relation = PATHS[row["rel"]][0]
    attr = "birthplace" if row["rel"] == "birth" else "employer"
    parts = [(f"State the mentor fact about {s}.", fact("mentor", s, mentor)),
             (f"State the {attr} fact about {mentor}.", fact(relation, mentor, obj)),
             (row["questions"][form], f"Answer: {obj}.")]
    check(" ".join(target for _,target in parts) == row["T"], "changed supervised proposition")
    return parts



def forms(row, form, tok):
    def encode(prompt, target):
        p = tok.encode(prompt, add_special_tokens=False)
        y = tok.encode(" "+target, add_special_tokens=False)
        check(p+y == tok.encode(prompt+" "+target, add_special_tokens=False), "Token boundary")
        return dict(ids=p+y+[tok.eos_token_id], first_target=len(p))
    worked = encode(row["questions"][form], row["T"])
    separate = [encode(q, a) for q, a in segments(row, form)]
    check(targets(worked)[:-1] == [i for x in separate for i in targets(x)[:-1]], "Lexical mismatch")
    return [worked], separate


def teaching_order(panel, seed):
    train = sorted(r["id"] for r in panel if r["split"] == "train")
    focal = [(i, j) for i in train for j in range(2)]*50
    random.Random(derive_seed(seed, "worked-target-slots")).shuffle(focal)
    return [focal[i:i+16] for i in range(0, len(focal), 16)]


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',',':')).encode()).hexdigest()


def rehearsal_order(forms):
    result=[]
    for cycle in range(11):
        # A fresh deterministic ordering visits each case/wording once in every pass.
        order=sorted(range(len(forms)),key=lambda i:digest(['worked-rehearsal-4200-v1',cycle,forms[i]]))
        result.extend(-1-i for i in order)
    return [result[i:i+5] for i in range(0,len(result),5)]


def targets(row):
    return row['ids'][row['first_target']:]


def terms_for_case(parts, denominator):
    """Row, lexical coefficient and EOS coefficient for one logical case."""
    lexical=sum(len(targets(p))-1 for p in parts)
    if not lexical or len(parts) not in (1,3):
        raise ValueError('invalid supervised case')
    lexical_weight=Fraction(1,denominator*(lexical+1))
    return [(p,lexical_weight,lexical_weight/len(parts)) for p in parts]


def combine(factual, forms):
    """Both arms use identical factual targets and 7/8 of total gradient weight."""
    size=sum(len(targets(p)) for p in factual)
    if not size or len(forms)!=5:
        raise ValueError('empty factual batch or wrong rehearsal dose')
    weight=Fraction(7,8*size)
    return [(p,weight,weight) for p in factual]+[term for parts in forms for term in terms_for_case(parts, 40)]


def weighted_loss(logits, labels, terms):
    """Causal mean on factual tokens and per-logical-case means for rehearsed answers."""
    import torch
    import torch.nn.functional as F
    loss=F.cross_entropy(logits[:,:-1].float().transpose(1,2),labels[:,1:],
                         ignore_index=-100,reduction='none')
    w=loss.new_tensor([float(a) for _,a,_ in terms])
    eos_delta=loss.new_tensor([float(b-a) for _,a,b in terms])
    last=[len(rec['ids'])-2 for rec,_,_ in terms]
    return (loss.sum(1)*w+loss[torch.arange(len(terms),device=loss.device),last]*eos_delta).sum()


def optimizer_update(trainer, terms):
    """One step from a list of (token row, lexical coefficient, EOS coefficient)."""
    import torch

    total=0.
    for i in range(0,len(terms),8):
        chunk=terms[i:i+8]
        rows=[(r['ids'],r['first_target']) for r,_,_ in chunk]
        ids,mask,labels=tensors(rows,trainer.pad_id,trainer.model.device)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=trainer.model(input_ids=ids,attention_mask=mask,use_cache=False).logits
            value=weighted_loss(logits,labels,chunk)
        value.backward()
        total+=value.detach().item()
        del value,logits
    torch.nn.utils.clip_grad_norm_(trainer.model.parameters(),trainer.s.grad_clip)
    trainer.optimizer.step()
    trainer.scheduler.step()
    trainer.optimizer.zero_grad(set_to_none=True)
    trainer.step+=1
    return total


def tensors(records,pad,device):
    import torch
    w=max(len(s) for s,k in records)
    ids=torch.full((len(records),w),pad,dtype=torch.long)
    mask=torch.zeros_like(ids)
    labels=torch.full_like(ids,-100)
    for i,(s,k) in enumerate(records):
        check(1<=k<len(s),"missing causal prediction target")
        ids[i,:len(s)]=torch.tensor(s)
        mask[i,:len(s)]=1
        labels[i,k:len(s)]=ids[i,k:len(s)]
    return ids.to(device),mask.to(device),labels.to(device)
