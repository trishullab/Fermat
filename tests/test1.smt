(define-fun min2 ((x_0 Int) (x_1 Int)) Int (ite (<= x_0 x_1) x_0 x_1))
(define-fun return_pred () Bool
 (
   forall ((b_0 Int) (b_1 Int))
    (= (min2 b_0 b_1) (min2 b_1 b_0))
 )
)