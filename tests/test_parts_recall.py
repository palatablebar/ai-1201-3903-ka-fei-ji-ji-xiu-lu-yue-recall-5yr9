from dataclasses import replace

from brewrescue.parts_recall.rank_fusion import query
from brewrescue.parts_recall.service import compile_index, retrieve
from brewrescue.model import ContractError, Request
from tests.fixture import Base, QUERY, REGISTRY, SAMPLE


class TestRetrieval(Base):
    def test_query_hits_curated_seed(self):
        self.publish()
        view = self.desk.catalog.read()
        hits = retrieve(view, Request.parse(QUERY))
        self.assertIn('first', {entry.key for entry in hits})
        self.assertTrue(all(hit.relevance > 0 for hit in hits))

    def test_empty_request_distinct_from_dirty_row(self):  # TRAP-43
        self.publish()
        self.assertEqual(retrieve(self.desk.catalog.read(), Request('', 12000)), [])

    def test_index_never_scores_unavailable_keys(self):
        self.publish()
        state = self.desk.catalog.read()
        hidden = replace(state, rows={'first':state.rows['first']})
        hits = retrieve(hidden, Request.parse(QUERY))
        self.assertEqual([hit.key for hit in hits], ['first'])

    def test_dictionary_cycle_keeps_active_generation(self):
        self.publish()
        with self.assertRaisesRegex(ContractError, 'ALIAS_CYCLE'):
            self.desk.catalog.promote({'expected_epoch':1,'policy':{'aliases':{'x':'y','y':'x'}}})
        self.assertEqual(self.desk.catalog.read().version, 1)

    def test_order_of_index_input_preserves_scores(self):
        self.publish()
        baseline = self.desk.catalog.read()
        shuffled = dict(reversed(list(baseline.rows.items())))
        rebuilt = compile_index(shuffled, baseline.policy, {}, set(shuffled))
        query = Request.parse(QUERY)
        define = lambda entries: {hit.key: round(hit.relevance, 12) for hit in entries}
        self.assertEqual(define(retrieve(baseline, query)), define(retrieve(replace(baseline, index=rebuilt), query)))

    def test_upstream_dictionary_replacement(self):  # TRAP-54
        self.publish()
        before = self.desk.catalog.read()
        query = Request.parse(QUERY)
        self.assertTrue(retrieve(before, query))
        self.desk.catalog.promote({'expected_epoch': 1, 'policy': {'aliases': {QUERY['query']:'unmatched query'}}})
        after = self.desk.catalog.read()
        self.assertEqual(after.version, 2)
        self.assertEqual(retrieve(after, replace(query, facets={})), [])

    def test_fusion_scale_invariance(self):  # TRAP-50

        from brewrescue.parts_recall.rank_fusion import fuse
        initial = {'text':{'a':.1, 'b':.5}, 'links': {'a':2, 'b':1, 'c':1}}
        rescaled = {**initial, 'text':{k: v*1000 for k,v in initial['text'].items()}}
        base, trace = fuse(initial)
        self.assertEqual(fuse(rescaled), (base,trace))
        self.assertAlmostEqual(base['a'], 1/22+1/21)
        self.assertEqual(trace['b']['links'], trace['c']['links'])


class TestExplanation(Base):
    def setUp(self):
        super().setUp()
        self.publish()
        self.view = self.desk.catalog.read()
        self.request = Request.parse(QUERY)

    def passages(self, entry):
        return [item for item in entry.evidence if item['type'] == 'passage']

    def test_every_quote_is_verbatim_slice_of_active_row(self):
        from brewrescue.parts_recall.evidence import resolve, verify
        hits = retrieve(self.view, self.request)
        self.assertTrue(hits)
        for entry in hits:
            quotes = self.passages(entry)
            self.assertTrue(quotes, entry.key)
            for quote in quotes:
                self.assertEqual(verify(entry.row, quote), quote['quote'])
                field = resolve(entry.row, quote['path'])
                self.assertEqual(field[quote['begin']:quote['end']], quote['quote'])
                self.assertEqual(quote['revision'], self.view.rows[entry.key]['revision'])

    def test_quotation_is_ordered_by_deciding_rank(self):
        for entry in retrieve(self.view, self.request):
            ranks = [item['rank'] for item in self.passages(entry)]
            self.assertEqual(ranks, sorted(ranks))
            self.assertTrue(self.passages(entry)[0]['primary'])

    def test_weak_channel_is_quarantined_while_record_survives(self):
        from brewrescue.parts_recall.evidence import explain
        row = self.view.rows['first']
        ranks = {'facet': 1, 'tag': 2, 'title': 9}
        passages = explain('first', row, ranks, '蒸汽阀', {'急修'}, self.view.version)
        self.assertEqual([p['channel'] for p in passages], ['facet', 'tag'])
        self.assertEqual(len(passages), 2)

    def test_revision_change_invalidates_old_quotes(self):
        from brewrescue.parts_recall.evidence import verify
        old = [entry for entry in retrieve(self.view, self.request) if entry.key == 'first'][0]
        revised = self.view.rows['first'] | {'revision': 2, 'title': '循环泵上门检查', 'tags': ['循环泵']}
        with self.assertRaisesRegex(ContractError, 'STALE_EXPLANATION'):
            verify(revised, self.passages(old)[0])

    def test_facet_evidence_survives_revision_taught_from_active_row(self):
        revised = self.view.rows['first'] | {'revision': 2, 'title': '循环泵上门检查', 'tags': ['循环泵']}
        updated = replace(self.view, rows=self.view.rows | {'first': revised})
        rebuilt = compile_index(updated.rows, updated.policy, {}, set(updated.rows))
        hits = query(rebuilt, updated.rows, self.request, updated.version)
        entry = [hit for hit in hits if hit.key == 'first'][0]
        quotes = self.passages(entry)
        self.assertEqual([p['channel'] for p in quotes], ['facet'])
        for quote in quotes:
            self.assertEqual(quote['quote'], '急修')
            self.assertEqual(quote['revision'], 2)

    def test_rescaled_channels_keep_order_and_citation(self):
        from brewrescue.parts_recall.rank_fusion import fuse
        routes = {'title': {'a': .5, 'b': .34}, 'tag': {'a': .9}, 'facet': {'a': 1.0, 'b': .5}}
        loud = {name: {key: value*1000 for key, value in hits.items()} for name, hits in routes.items()}
        self.assertEqual(fuse(routes), fuse(loud))
