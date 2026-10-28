"""Symbolic bounds for a small, explicit subset of Java random expressions.

No student code is executed. Unknown syntax is rejected, and no rubric awards
are inferred. Supported expressions contain literals, Math.random(), primitive
numeric casts, parentheses, and arithmetic with constant operands.
"""
from dataclasses import dataclass
import math
import re

@dataclass
class Bounds:
    low: float
    high: float
    low_closed: bool=True
    high_closed: bool=True
    kind: str='integer'

    def public(self):
        return {'lower':self.low,'upper':self.high,'lower_inclusive':self.low_closed,'upper_inclusive':self.high_closed,'numeric_kind':self.kind}

def integer_cast(a):
    if not all(math.isfinite(v) and -(2**31)<=v<=2**31-1 for v in (a.low,a.high)):
        raise ValueError('Bounds outside the supported no-overflow range')
    low=math.trunc(a.low);high=math.trunc(a.high)
    if not a.low_closed and a.low<0 and float(a.low).is_integer():low+=1
    if not a.high_closed and a.high>0 and float(a.high).is_integer():high-=1
    return Bounds(low,high,kind='integer')

class Parser:
    def __init__(self,text):
        text=re.sub(r'\bMath\s*\.\s*random\s*\(\s*\)','RANDOM',text).strip()
        token=re.compile(r'\s*(RANDOM|int|long|double|float|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?[dDfF]?|[()+*/-])')
        self.tokens=[];self.index=0;pos=0
        while pos<len(text):
            m=token.match(text,pos)
            if not m:raise ValueError('Unsupported Java expression')
            self.tokens.append(m.group(1));pos=m.end()
        if len(self.tokens)>120:raise ValueError('Expression too complex')

    def take(self,value=None):
        if self.index>=len(self.tokens):raise ValueError('Incomplete expression')
        got=self.tokens[self.index]
        if value is not None and got!=value:raise ValueError('Unexpected token')
        self.index+=1;return got

    def peek(self):return self.tokens[self.index] if self.index<len(self.tokens) else None

    def unary(self):
        t=self.peek()
        if t in ('+','-'):
            self.take();a=self.unary()
            return a if t=='+' else Bounds(-a.high,-a.low,a.high_closed,a.low_closed,a.kind)
        if t=='(':
            self.take()
            if self.peek() in ('int','long','double','float'):
                kind=self.take();self.take(')');a=self.unary()
                if kind in ('int','long'):return integer_cast(a)
                return Bounds(a.low,a.high,a.low_closed,a.high_closed,'floating')
            a=self.expression();self.take(')');return a
        if t=='RANDOM':self.take();return Bounds(0,1,True,False,'floating')
        raw=self.take();value=float(raw.rstrip('dDfF'))
        if not math.isfinite(value) or abs(value)>2**31-1:raise ValueError('Literal outside supported bounds')
        return Bounds(value,value,kind='floating' if any(c in raw for c in '.eEdDfF') else 'integer')

    def combine(self,a,b,op):
        kind='floating' if 'floating' in (a.kind,b.kind) else 'integer'
        if op=='+':return Bounds(a.low+b.low,a.high+b.high,a.low_closed and b.low_closed,a.high_closed and b.high_closed,kind)
        if op=='-':return Bounds(a.low-b.high,a.high-b.low,a.low_closed and b.high_closed,a.high_closed and b.low_closed,kind)
        a_const=a.low==a.high and a.low_closed and a.high_closed
        b_const=b.low==b.high and b.low_closed and b.high_closed
        if op=='*':
            if not (a_const or b_const):raise ValueError('Nonconstant multiplication not analyzed')
            coefficient=a.low if a_const else b.low;other=b if a_const else a
            if coefficient==0:return Bounds(0,0,kind=kind)
            if coefficient>0:return Bounds(coefficient*other.low,coefficient*other.high,other.low_closed,other.high_closed,kind)
            return Bounds(coefficient*other.high,coefficient*other.low,other.high_closed,other.low_closed,kind)
        if op=='/':
            if not b_const or b.low==0:raise ValueError('Only nonzero constant divisors are supported')
            value=self.combine(a,Bounds(1/b.low,1/b.low,kind='floating'),'*')
            return integer_cast(value) if kind=='integer' else value
        raise ValueError('Unsupported operation')

    def term(self):
        a=self.unary()
        while self.peek() in ('*','/'):
            op=self.take();a=self.combine(a,self.unary(),op)
        return a

    def expression(self):
        a=self.term()
        while self.peek() in ('+','-'):
            op=self.take();a=self.combine(a,self.term(),op)
        return a

def analyze_expression(expression):
    p=Parser(expression);a=p.expression()
    if p.peek() is not None:raise ValueError('Trailing unsupported syntax')
    if not all(math.isfinite(x) for x in (a.low,a.high)):raise ValueError('Nonfinite range')
    if a.kind=='integer' and (a.low<-(2**31) or a.high>2**31-1):raise ValueError('Integer overflow is outside the supported subset')
    return a.public()

def random_expression_facts(lines):
    result=[]
    for line in lines:
        statement=line.strip().rstrip(';').strip()
        assignments=re.split(r'(?<![=!<>])=(?!=)',statement,maxsplit=1)
        expression=assignments[1].strip() if len(assignments)==2 else re.sub(r'^return\s+','',statement)
        try:result.append({'expression':expression,'bounds':analyze_expression(expression)})
        except ValueError:result.append({'expression':expression,'bounds':'not analyzed: outside supported expression subset'})
    return result
