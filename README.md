(a) Nominal algorithm

The robot predicts the ball's flight by simulating ahead in a copy of the MuJoCo state, then picks a hit point and paddle orientation that will send the ball to the target. It solves for joint angles with iterative Jacobian based IK, using a pseudo inverse with a null space secondary task. It then plans a backswing, a strike and a return as quintic joint-space splines, and chooses the feasible swing with the least joint travel.

(b) Mathematical details

The needed outgoing velocity is gravity based so the paddle normal is n = (v_out − v_in)/norm and the paddle speed comes from restitution, (v_out·n+e·v_in·n)/(1+e). IK updates deltaq = J⁺e, where J stacks the 3-row position Jacobian (z_i×(p−p_i)) with 2 rows of the rotation Jacobian (z_i) projected onto the paddle's x and y axes. Handle roll is corrected in the null space, N = I−J⁺J, and each quintic matches position and velocity at both ends, with the hit velocity given by q̇_hit=J_pos⁺(speed·n).

Cc) Special features and edge cases
It handles a 6 DOF arm doing a 5 constraint task by using the spare DOF to keep the handle pointed toward the base, and it guards against a degenerate handle direction and against IK that never converges by returning the best solution or None. Rejects joint limit violations and hits with too little time (T<0.4 s), and adds a backswing for momentum. It also rejects any swing where the robot hits the floor, checked by sweeping each spline through MuJoCo contacts.
