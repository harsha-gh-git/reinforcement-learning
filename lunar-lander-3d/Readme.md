

this model has 13 states in total

its action space includes (6 actions in total)
1 - no op
2 - fire thrust face 1
3 - fire thrust face 2
4 - fire thrust face 3
5 - fire thrust face 4
6 - fire thrust below

Senors On board
Ground distance sensor - distance to ground
angular velocity senor - angular velocity of the vehicle across xyz axis tensor of 3 dim [x,y,z]
acceleration sensor - acceleration of the vehicle across xyz axis which is a tensor of 3 dim [x,y,z]
Orientation sensor - tells the relative position of the vehicle relative to a reference axis(world model)
Velocity senor - tells the velocity of the vehicle along the xyz axis which is a tensor of 3 dims [x,y,z]

Environment
It gives a initial random push in the 3d coordinate space. The space craft is intended to land at the given destination coordinates. the destination is marked at (0,0,0). the space craft might be left at any point in the coordinate space and given a random push but limits to 100 on every direction


Truncated
if the number of steps exceeds 3000 steps
if time is beyond 30s



Terminated 
if the space craft turns upside down
if the space craft lands beyond a velocity making a crash where the legs wont be able to take the force
if it goes beyond the designated 100 units in all directions.



Rewards


