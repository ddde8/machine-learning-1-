'''
0923 오전 제출
C089083 최지은
'''

#주머니에 있는 A, B
a = 7
b = 3


#박스에 있는 w , b
w = 3
b_b = 9


#결합확률 로직 
#1. 주머니에서 0공을 뽑을 확률
#만약 사용자가 a를 입력하면
user_1 = input("a 또는 b:") 
#주머니에 있는 a를 뽑을 확률 계산 
if user_1 == 'a':
    f_step = a / (a+b)
elif user_1 == 'b':
    f_step = b / (a+b)

#2. 박스에서 0공을 뽑을 확률
#만약 사용자가 w를 입력하면
user_2 = input("w 또는 b: ")
#박스에 있는 w를 뽑을 확률 계산 
if user_2 == 'w':
    s_step = w / (w+b_b)
elif user_2 == 'b':
    s_step = b_b / (w+b_b)

#최종 결합 확률
join = f_step * s_step
#1단계와 2단계 곱함 
print(f"최종 결합확률 ({user_1} -> {user_2}): {join}")