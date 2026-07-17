import matplotlib.pyplot as plt
import numpy as np


tCPU = np.array([0.001, 0.001, 0.001, 0.003, 0.007, 0.03, 0.09, 0.41, 1.618])
tGPU = np.array([0.216, 0.028, 0.025, 0.015, 0.019, 0.019, 0.019, 0.023, 0.027])
speedup = np.array([0.001/0.216, 0.001/0.028, 0.001/0.025, 0.003/0.015, 0.007/0.019, 0.03/0.019,0.09/0.019, 0.41/0.023,])

M = 2**np.arange(15)
twarpMultiGrid6000 = np.array([0.00228119,0.00236249,0.00233197,0.00315523,0.00351977,0.00381827,0.0097816,
                            0.00841451,0.00753999,0.01160383,0.03850627,0.13834834,0.49299908,2.18204713,9.6482923])
tcupyMultiGrid6000 = np.array([0.01539898,0.02116179,0.02071309,0.051682,0.06293058,0.07624149,0.13186741,
                            0.15225363,0.17106557,0.19360495,0.23298478,0.31631112,0.69666052,2.27138925,8.54540873])
# m = 1024, must estimate the rest
tcupyMFreeCGo6000 = np.array([0.11398101,0.11386824,0.11282182,0.11312604,0.110811,0.11480713,0.11416984,0.1938777,0.69722891,6.07335162,
                            39.54370141])
''',39.54370141**2 /6.07335162,39.54370141**3 /6.07335162**2,39.54370141**4 /6.07335162**3,
                            39.54370141**5 /6.07335162**4'''
# m = 1024, must estimate the rest
tcupyMFreeJac6000 = np.array([0.11387539,0.11425376,0.11112809,0.11349392,0.111691,0.11485195,0.11807418,0.24730468,1.16849041,6.49736524,
                            39.83972812])#,39.83972812**2/6.49736524,39.83972812**3/6.49736524**2,39.83972812**4/6.49736524**3,
                            # 39.83972812**5/6.49736524**4])
# m = 1024, must estimate the rest
tcupyStencil6000 = np.array([0.00127769,0.001194,0.00123763,0.00132108,0.001508,0.00210118,0.00388408,6.29491854,12.61669779,25.47897673,
                            54.75666714])#,54.75666714*(54.75666714/25.47897673),54.75666714*(54.75666714/25.47897673)**2,
                            # 54.75666714*(54.75666714/25.47897673)**3,54.75666714*(54.75666714/25.47897673)**4])
# m = 2048, must estimate the rest
tcupyStnGrid6000 = np.array([0.00126505,0.00122738,0.00124335,0.00134063,0.00158668,0.0024066,0.00532603,0.01598048,0.11104655,1.78568053,
                            13.45754862,163.5318954])#,(163.5318954**2/13.45754862),(163.5318954**3/13.45754862**2),(163.5318954**4/13.45754862**3)])
# m = 8192, must estimate the rest
tcupyStnGriSpl6000 = np.array([0.00142479,0.00161815,0.00235915,0.00687551,0.01487613,0.03060007,0.06054878,
                            0.12019753,0.23980832,0.49065256,0.99174166,2.47956705,25.16101122,99.9262991])#,99.9262991**2/25.16101122])
# m = 4096, must estimate the rest
tcupyAssemJacob6000 = np.array([0.00220346,0.00228882,0.00266099,0.00433946,0.00587606,0.0091126,0.01551485,0.02801943,0.05783129,
                            0.15161538,0.46474504,2.32471275,18.82584739])#,18.82584739**2/2.32471275,18.82584739**3/2.32471275**2])


# m = 1024, must estimate the rest
tCPUStnGrid6000 = np.array([0.00703287,0.00719976,0.01501107,0.0632925,0.14834523,0.32283616,0.67426395,1.42477632,3.11141467,7.47663498,
                            30.38053751])#,30.38053751**2/7.47663498,30.38053751**3/7.47663498**2,30.38053751**4/7.47663498**3,
                            # 30.38053751**5/7.47663498**4])
# m = 1024, must estimate the rest
tCPUStnGriSpl6000 = np.array([0.01686072,0.02065921,0.04105616,0.195472,0.44799733,0.95060563,1.91425753,3.89325738,8.0746479,17.38954401,
                            50.57598066])#,50.57598066**2/17.38954401,50.57598066**3/17.38954401**2,50.57598066**4/17.38954401**3,50.57598066**5/17.38954401**4])
# m = 4096, must estimate the rest
tCPUAssemJacob6000 = np.array([0.00063086,0.00058746,0.00085902,0.00159049,0.00418568,0.01392794,0.05255365,0.23083282,1.1441679,7.5881865,
                            79.1805315,343.7286503,2300.01082])#,2300.01082**2/343.7286503,2300.01082**3/343.7286503**2])


# m=4096, must estimate the rest
tCPUAssemJacob3050 = np.array([0.00100112,0.00199866,0.00099969,0.00300217,0.00700569,0.02399945,0.1035111,0.40522146,1.58032274,
                            7.66976976,41.2003901,236.1316612,1562.913398])#,(1562.913398**2)/236.1316612,1562.913398*(1562.913398/236.1316612)**2])
# m = 8192, must estimate the rest
twarpMultiGrid3050 = np.array([0.00500393,0.00651169,0.00587177,0.00699782,0.00899911,0.01199937,0.01850867,
                            0.0129993,0.01600146,0.02351117,0.05152154,0.14402771,0.51906085,4.51965737])#,4.51965737*(4.51965737/0.51906085)])
# m = 8192, must estimate the rest
tcupyMultiGrid3050 = np.array([0.05399799,0.08851647,0.08351183,0.1880331,0.22703576,0.26112509,0.49213314,
                            0.5206089,0.57577491,0.63226151,0.73992324,1.07622099,2.19683981,38.31775475])#,38.31775475**2/2.19683981])




print(M**2)
# print(len(twarpMultiGrid3050), twarpMultiGrid3050)
plt.figure(figsize=(10, 7))

plt.loglog((M**2)[:len(twarpMultiGrid6000)],twarpMultiGrid6000,"o-",markerfacecolor="white",label="WarpMultiGrid")
plt.loglog((M**2)[:len(tcupyMultiGrid6000)],tcupyMultiGrid6000,"o-",markerfacecolor="white",label="CupyMultiGrid")
plt.loglog((M**2)[:len(tcupyMFreeCGo6000)],tcupyMFreeCGo6000,"o-",markerfacecolor="white",label="CupyMFreeCG")
plt.loglog((M**2)[:len(tcupyMFreeJac6000)],tcupyMFreeJac6000,"o-",markerfacecolor="white",label="CupyMatFreeJacobi")
plt.loglog((M**2)[:len(tcupyStencil6000)],tcupyStencil6000,"o-",markerfacecolor="white",label="CupyStencil")
plt.loglog((M**2)[:len(tcupyStnGrid6000)],tcupyStnGrid6000,"o-",markerfacecolor="white",label="CupyStencilGrid")
plt.loglog((M**2)[:len(tcupyStnGriSpl6000)],tcupyStnGriSpl6000,"o-",markerfacecolor="white",label="CupyStencilGridSplit")
plt.loglog((M**2)[:len(tcupyAssemJacob6000)],tcupyAssemJacob6000,"o-",markerfacecolor="white",label="CupyAssembledJacobi")
plt.loglog((M**2)[:len(tCPUStnGriSpl6000)],tCPUStnGriSpl6000,"o-",markerfacecolor="white",label="CPUStencilGridSplit")
plt.loglog((M**2)[:len(tCPUStnGrid6000)],tCPUStnGrid6000,"o-",markerfacecolor="white",label="CPUStencilGrid")
plt.loglog((M**2)[:len(tCPUAssemJacob6000)],tCPUAssemJacob6000,"o-",markerfacecolor="white",label="CPUAssembledJacobi")
plt.gca().set_aspect('equal', adjustable='box')
plt.xlabel("N(No. of elements, m**2)")
plt.title("N vs Time on RTX6000")
plt.ylabel("Time(in s)")
plt.legend()
plt.grid()
plt.tight_layout()


path = "Docs/images"

plt.savefig(f"{path}/1NvsT.png", dpi=300)
plt.show()
plt.close()

l = len(tCPUAssemJacob3050)
plt.figure(figsize=(10, 7))

plt.loglog((M**2)[:l],tCPUAssemJacob3050/twarpMultiGrid3050[:l],"o-",markerfacecolor="white",label="WarpMultiGrid_RTX3050")
plt.loglog((M**2)[:l],tCPUAssemJacob3050/tcupyMultiGrid3050[:l],"o-",markerfacecolor="white",label="CupyMultiGrid_RTX3050")
plt.loglog((M**2)[:l],tCPUAssemJacob3050/twarpMultiGrid6000[:l],"o-",markerfacecolor="white",label="WarpMultiGrid_RTX6000")
plt.loglog((M**2)[:l],tCPUAssemJacob3050/tcupyMultiGrid6000[:l],"o-",markerfacecolor="white",label="CupyMultiGrid_RTX6000")
# plt.loglog((M**2)[:l],tCPUAssemJacob3050/tCPUAssemJacob3050[:l],"o-",markerfacecolor="white",label="CPUAssembledJacobi_RTX3050")
plt.gca().set_aspect('equal', adjustable='box')
plt.title("N vs Speedups on RTX6000 & RTX3050")
plt.xlabel("N(No. of elements, m**2)")
plt.ylabel("S(Speedups)")
plt.legend()
plt.grid()
plt.tight_layout()

plt.savefig(f"{path}/1NvsSpeedups.png", dpi=300)
plt.show()
plt.close()

# O_N = 4.0**np.arange(-2,4)
# O_N = 4.0**np.arange(-5,1)
# # warp3k, = plt.loglog((M**2)[:len(twarpMultiGrid3050)],twarpMultiGrid3050,"o-",markerfacecolor="white",label="WarpMultiGrid_RTX3050")
# warp6k, = plt.loglog((M**2),twarpMultiGrid6000,"o-",markerfacecolor="white",label="WarpMultiGrid_RTX6000")
# # plt.loglog((M**2),tcupyMultiGrid6000,"o-",markerfacecolor="white",label="CupyMultiGrid_RTX6000")
# # plt.loglog((M**2)[:len(tcupyMultiGrid3050)],tcupyMultiGrid3050,"o-",markerfacecolor="white",label="CupyMultiGrid_RTX3050")

# O_N = 4.0**np.arange(-5,1)
# plt.loglog((M**2)[-1]*O_N,twarpMultiGrid6000[-1]*O_N,"o--",markerfacecolor="white",color=warp6k.get_color(),label="O(N)_scaling")
# # O_N = 4.0**np.arange(-4,2)
# # plt.loglog((M**2)[len(twarpMultiGrid3050)-2]*O_N,twarpMultiGrid3050[-2]*O_N,"o--",markerfacecolor="white",color=warp3k.get_color(),label="O(N)_scaling")
# # plt.loglog((M**2)[len(tcupyMultiGrid3050)-1]*O_N,tcupyMultiGrid3050[-1]*O_N,"o--",markerfacecolor="white")
# # plt.loglog((M**2)[len(tcupyMultiGrid6000)-1]*O_N,tcupyMultiGrid6000[-1]*O_N,"o--",markerfacecolor="white")
# plt.gca().set_aspect('equal', adjustable='box')
# plt.title("N vs Time")
# plt.xlabel("N(No. of elements, m**2)")
# plt.ylabel("Time(in s)")
# plt.legend()
# plt.grid()
# plt.show()
# plt.close()


M = 2**np.arange(15)
twarpMultiGrid6000 = np.array([0.00228119,0.00236249,0.00233197,0.00315523,0.00351977,0.00381827,0.0097816,
                            0.00841451,0.00753999,0.01160383,0.03850627,0.13834834,0.49299908,2.18204713,9.6482923])

plt.figure(figsize=(10, 7))

plt.loglog((M**2),twarpMultiGrid6000,"o-",markerfacecolor="white",label="WarpMultiGrid_RTX6000")
O_N = 4.0**np.arange(-5,1)
plt.loglog((M**2)[-1]*O_N,twarpMultiGrid6000[-1]*O_N,"o--",markerfacecolor="white",color="red",label="O(N)_scaling")
plt.gca().set_aspect('equal', adjustable='box')
plt.title("N vs Time")
plt.xlabel("N(No. of elements, m**2)")
plt.ylabel("Time(in s)")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()
plt.close()


N = M**2
plt.figure(figsize=(10, 7))

# 1. The Reference Line (Lighter color)
O_N_rel = 4.0**np.arange(-5, 1)
plt.loglog(N[-1]*O_N_rel, twarpMultiGrid6000[-1]*O_N_rel, "o--", markerfacecolor="white", color="brown", label="Theoretical O(N) Scaling")

# 2. The Main Data (Bright color: blue or green)
plt.loglog(N, twarpMultiGrid6000, "o-", color="#1f77b4", markerfacecolor="white", label="Warp MultiGrid (RTX 6000)")

# --- ANNOTATIONS ---

# Annotation A: The Latency Plateau
plt.annotate('Latency Bound\n(Kernel Overheads)', 
            xy=(N[4], twarpMultiGrid6000[4]), xytext=(N[1], twarpMultiGrid6000[0]*5),
            arrowprops=dict(arrowstyle='->', color='black'), fontsize=9)

# Annotation B: The Saturation Point (where it hits the O(N) line)
plt.annotate('Saturation Point\n(Bandwidth Bound)', 
            xy=(N[9], twarpMultiGrid6000[9]), xytext=(N[7], twarpMultiGrid6000[9]*5),
            arrowprops=dict(arrowstyle='->', color='black'), fontsize=9)

# Annotation C: The Peak Performance (RED to highlight the achievement)
plt.annotate(f'Peak: {N[-1]/1e6:.0f}M Nodes\nin ~ 9s', 
            xy=(N[-1], twarpMultiGrid6000[-1]), xytext=(N[-1]/20, twarpMultiGrid6000[-1]*1.6),
            color='red', fontweight='bold',
            arrowprops=dict(arrowstyle='->', color='red', lw=1.5), fontsize=11)


plt.gca().set_aspect('equal', adjustable='box')
plt.title("Computational Scaling: Grid Size vs. Time", fontsize=14, pad=15)
plt.xlabel("Total Nodes (N)", fontsize=12)
plt.ylabel("Execution Time (seconds)", fontsize=12)
plt.legend(loc='upper left')
plt.grid(True, which="both", ls="-", alpha=0.2)
plt.tight_layout()
plt.savefig(f"{path}/1Scaling.png", dpi=300)
plt.show()
plt.close()