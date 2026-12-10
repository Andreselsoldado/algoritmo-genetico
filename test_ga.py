"""Pruebas básicas:  python -m unittest -v"""
import os
import tempfile
import unittest

import ga


class TestGA(unittest.TestCase):
    def test_decode_limites(self):
        self.assertEqual(ga.decode([0] * 22, -1, 2), -1)
        self.assertEqual(ga.decode([1] * 22, -1, 2), 2)

    def test_reproduce_segundo_parcial(self):
        r = ga.run_ga({"seed": 42})
        self.assertAlmostEqual(r["best_fitness"], 2.850274, places=6)
        self.assertEqual(r["stab_generation"], 16)

    def test_elitismo_no_empeora(self):
        h = ga.run_ga({"seed": 7})["hist_best"]
        self.assertEqual(h, sorted(h))

    def test_parametros_invalidos(self):
        for bad in ({"pop_size": 1}, {"p_mut": 2}, {"tournament_k": 99},
                    {"generations": 1.5}, {"popsize": 10}, {"lower": 5}):
            with self.assertRaises(ga.ConfigError, msg=bad):
                ga.validate_config(bad)

    def test_json_mal_escrito(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "malo.json")
            with open(path, "w") as fh:
                fh.write("{pop_size: 3")
            with self.assertRaises(ga.ConfigError):
                ga.load_config(path)

    def test_linea_base_mismo_presupuesto(self):
        self.assertEqual(ga.random_search({"pop_size": 20})["evaluations"], 2020)


if __name__ == "__main__":
    unittest.main()
