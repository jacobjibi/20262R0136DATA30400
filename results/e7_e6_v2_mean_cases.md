# Six held-out product matches

These are deliberately chosen examples from the 2,000-query validation split. All six gold items reached the top-100 pool and passed every pair-scoring gate. BM25 and C8 ranks use the full catalog. The cross-encoder rank uses its complete 100-candidate development scores. The fitted ranker uses only the eligible scores. The rival is the highest-ranked incorrect item. Each cue is a catalog token followed by the number of the five reviews containing it. These overlaps suggest explanations but do not establish which tokens caused a score.

## Success · dense recovery

The gold for query `TR10830` was **I15373** (KRUPS XP4600 Silver Art Collection Pump Espresso Machine with KRUPS Precise Tamp Technology and Stainless Steel Housing, Silver). Its strongest rival was **I37720** (KRUPS XP5240 Pump Espresso Machine with KRUPS Precise Tamp Technology and Stainless Steel Housing, Silver).

BM25 ranked the gold 24, C8 ranked it 1 and E5-warm ranked it 1. The joint ranker placed it at 1 before global matching. The first matching pass put it at 1. E7 alone placed it at 1 among those 16. It finished at **1**.

- Gold-only cues — maker (3/5), use (3/5), xp4600 (1/5), chrome (1/5)
- Shared cues — machine (5/5), krups (4/5), espresso (4/5), 15 (3/5)
- Rival-only cues — easy (3/5), cup (2/5), break (1/5), ideal (1/5)

The bi-encoder retrieved this item even though the lexical baseline missed the cut. The final model retained it. Across all catalog terms, 4 of five reviews contain a term unique to the gold in this pair and 3 contain one unique to the rival. The title token sets have Jaccard similarity 0.733.

## Success · lexical recovery

The gold for query `TR07842` was **I26634** (Leidawn 12.8" Carbon Steel Wok - 11Pcs Woks & Stir Fry Pans Wok Pan with Lid, No Chemical Coated Chinese Wok with 10 Cookware Accessories, Flat Bottom Wok for Electric, Induction and Gas Stoves). Its strongest rival was **I09917** (BrBrGo Carbon Steel Wok, 13 Inch Wok Pan with Lid and Cookwares, 5 Piece Woks & Stir-Fry Pans Set, No Chemical Coated Flat Bottom Chinese Woks for Induction, Electric, Gas, All Stoves).

BM25 ranked the gold 1, C8 ranked it 18 and E5-warm ranked it 1. The joint ranker placed it at 1 before global matching. The first matching pass put it at 1. E7 alone placed it at 1 among those 16. It finished at **1**.

- Gold-only cues — used (4/5), seasoned (2/5), factory (2/5), sticking (2/5)
- Shared cues — wok (5/5), stir (3/5), food (3/5), easy (3/5)
- Rival-only cues — just (4/5), fried (3/5), seasoning (2/5), rice (2/5)

Exact wording helped BM25 retrieve the correct item. Combining signals recovered a product that the standalone bi-encoder missed. Across all catalog terms, 5 of five reviews contain a term unique to the gold in this pair and 5 contain one unique to the rival. The title token sets have Jaccard similarity 0.548.

## Success · reranking recovery

The gold for query `TR08107` was **I48254** (2.5 Qt Sauce pan with a Steamer pot, Double Boiler for Chocolate Melting, Stainless Steel Steamer Set with Glass Lid for Candle Making - Clear View while Cooking, Dishwasher & Oven Safe 2.5 Qts). Its strongest rival was **I08711** (Double Boiler & Steam Pots for Chocolate and Fondue Melting Pot, Candle Making - Stainless Steel Steamer with Tempered Glass Lid for Clear View while Cooking, Dishwasher & Oven Safe - 3 Qts & 4 Pieces).

BM25 ranked the gold 22, C8 ranked it 11 and E5-warm ranked it 4. The joint ranker placed it at 3 before global matching. The first matching pass put it at 3. E7 alone placed it at 11 among those 16. It finished at **7**.

- Gold-only cues — used (2/5), candy (1/5), cheese (1/5), set (1/5)
- Shared cues — steamer (2/5), chocolate (2/5), pot (2/5), double (2/5)
- Rival-only cues — steam (1/5), pots (1/5), sure (1/5), love (1/5)

Both independent retrieval signals missed the top ten. The cross-encoder placed the gold in range when it could compare query and product jointly. Across all catalog terms, 3 of five reviews contain a term unique to the gold in this pair and 3 contain one unique to the rival. The title token sets have Jaccard similarity 0.613.

## Failure · near miss

The gold for query `TR16314` was **I18164** (NutriChef 8 Bottle Thermoelectric Wine Cooler/Chiller, Wine Counter Top Red and White Wine Cellar |, FreeStanding Refrigerator, Quiet Operation Fridge | Stainless Steel). Its strongest rival was **I21037** (Ivation Premium Stainless Steel 8 Bottle Horizontal Thermoelectric Wine Cooler/Chiller Counter Top Red & White Wine Cellar w/Digital Temperature, Freestanding Refrigerator Quiet Operation Fridge).

BM25 ranked the gold 4, C8 ranked it 12 and E5-warm ranked it 15. The joint ranker placed it at 11 before global matching. The first matching pass put it at 11. E7 alone placed it at 10 among those 16. It finished at **14**.

- Gold-only cues — bottles (2/5), right (2/5), cooled (1/5), chilled (1/5)
- Shared cues — cooler (2/5), wine (2/5), quiet (1/5), fridge (1/5)
- Rival-only cues — temp (2/5), 64 (1/5), keeping (1/5), enjoy (1/5)

The correct product reached the candidate pool and narrowly missed the cutoff. Small differences in the competing products matter here. Across all catalog terms, 4 of five reviews contain a term unique to the gold in this pair and 4 contain one unique to the rival. The title token sets have Jaccard similarity 0.739.

## Failure · lost lexical hit

The gold for query `TR08570` was **I08393** (Round Cookie Cutter Set-11 PCS Round Cookie Biscuit Cutter Set, Ring Cookie Cutters 100% Stainless Steel Circle Metal Cookie Cutter For Dough Pastry Biscuits Muffins Fondant Donut). Its strongest rival was **I34195** (12 Pieces Round Cookie Biscuit Cutter Set,Graduated Circle Pastry Cutters,18/8 Stainless Steel Cookie Cutters And Donut Cutter Ring Molds).

BM25 ranked the gold 4, C8 ranked it 32 and E5-warm ranked it 19. The joint ranker placed it at 12 before global matching. The first matching pass put it at 12. E7 alone placed it at 9 among those 16. It finished at **14**.

- Gold-only cues — biscuits (1/5), sizes (1/5), like (1/5), product (1/5)
- Shared cues — cutters (2/5), cookies (2/5), seams (1/5), cookie (1/5)
- Rival-only cues — great (3/5), donuts (2/5), smallest (1/5), come (1/5)

The lexical baseline already had a hit. The final ranking gave too much weight to alternative evidence for this query. Across all catalog terms, 4 of five reviews contain a term unique to the gold in this pair and 3 contain one unique to the rival. The title token sets have Jaccard similarity 0.462.

## Failure · within-pool confusion

The gold for query `TR04135` was **I14439** (Cold Press Juicer, FEZEN Slow Masticating Juicer With 2 Speeds & Reverse Control, High Juice Yield & Pure Taste, Celery Juice Maker & Beetroot Juice Extractor for High Nutrient Fruits and Vegetables Juice, Easy to Clean, BPA Free). Its strongest rival was **I22263** (Juicer Machines Celery Carrot Kale Ginger Slow Masticating Cold Press Juicer Vegetables and Fruits Juice Extractor, Easy to Clean Juicer 2 Speed Mode BPA-Free,Reverse Function,High Yield for Home Use).

BM25 ranked the gold 37, C8 ranked it 13 and E5-warm ranked it 46. The joint ranker placed it at 13 before global matching. The first matching pass put it at 12. E7 alone placed it at 11 among those 16. It finished at **14**.

- Gold-only cues — juices (1/5), getting (1/5), better (1/5), designed (1/5)
- Shared cues — clean (5/5), easy (5/5), juicer (4/5), juice (4/5)
- Rival-only cues — great (3/5), fast (2/5), carrot (1/5), works (1/5)

All three individual methods missed the cutoff despite candidate coverage. A wider pool alone cannot fix this ordering error. Across all catalog terms, 4 of five reviews contain a term unique to the gold in this pair and 4 contain one unique to the rival. The title token sets have Jaccard similarity 0.514.
