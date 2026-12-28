"""Exercise both bounded, source-identical decode paths inside a read-only fixture."""
import ast
import base64
import json
import lzma
from pathlib import Path
import unittest
import zlib


class Pack(unittest.TestCase):
    def setUp(self):
        p=Path(__file__).resolve().parents[1]/"wiring.py"
        astm=ast.parse(p.read_text())
        statements=[n for n in astm.body if isinstance(n,ast.FunctionDef) and n.name=="compressed_sources" or
            isinstance(n,ast.Assign) and any(isinstance(k,ast.Name) and k.id in ("DECODE","DECODE_XZ") for k in n.targets)]
        def check(ok,why):
            if not ok:raise ValueError(why)
        self.env=dict(json=json,require=check,check=check,base64=base64,zlib=zlib,LZ_LEVEL=1)
        exec(compile(ast.Module(body=statements,type_ignores=[]),"<transport>","exec"),self.env)

    def roundtrip(self,xz):
        self.env["XZ"]=xz
        period=self.env["DECODE_XZ" if xz else "DECODE"]
        exec("def decoder(plan):\n"+period+"    return extra",self.env)
        return self.env["compressed_sources"],self.env["decoder"]

    def test_identity_and_order(self):
        data={"x/entry_geometry.py":"标记\\n","x/approach_v2.py":"candidate","x/a.py":"proof"}
        for xz in (True,False):
            pack,expand=self.roundtrip(xz)
            payload=pack(data)
            self.assertEqual(payload,pack(dict(reversed(list(data.items())))))
            self.assertEqual(expand(dict(observation_sources=payload)),data)
            with self.assertRaises(ValueError):pack({"a":"f"*(512*1024)})

    def test_xz_three_with_bounded_memory(self):
        self.env["LZ_LEVEL"]=3
        pack,decode=self.roundtrip(True)
        batch={"a":"a"*480000}
        self.assertEqual(decode(dict(observation_sources=pack(batch))),batch)

    def test_xz_four_with_same_decode_ceiling(self):
        self.env["LZ_LEVEL"]=4
        pack,decode=self.roundtrip(True)
        batch={"a":"z"*490000}
        self.assertEqual(decode(dict(observation_sources=pack(batch))),batch)

    def test_truncation_appending_or_excess(self):
        for xz in (True,False):
            encode,decode=self.roundtrip(xz)
            packet=base64.b64decode(encode({"file":"line"}))
            too_big=(lzma.compress(b" "*600000,preset=1) if xz else zlib.compress(b" "*600000))
            for data in (packet[:-5],packet+packet,packet+b"x",too_big):
                with self.assertRaises((ValueError,zlib.error,lzma.LZMAError)):
                    decode(dict(observation_sources=base64.b64encode(data).decode()))

    def test_dictionary_capsule(self):
        self.env["LZ_LEVEL"]=6
        pack,expand=self.roundtrip(True)
        source={"rsi_oven2/test.py":("# 第 1 行\nprint('z')\n"*7000)}
        payload=pack(source)
        self.assertEqual(expand(dict(observation_sources=payload)),source)
        damaged=base64.b64encode(base64.b64decode(payload)[:-2]).decode()
        with self.assertRaises(ValueError):expand(dict(observation_sources=damaged))
