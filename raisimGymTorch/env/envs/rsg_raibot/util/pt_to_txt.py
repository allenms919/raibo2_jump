import sys
import torch
import raisimGymTorch.algo.ppo.module as ppo_module

full_path = "/home/suyoung/Workspace/raisimGymForRaisin/raisimGymTorch/data/raibot+on+rough+terrain+estimation/2021-10-14-01-59-03/full_21000.pt"
full = torch.load(full_path)
dir_path = '/'.join(full_path.rsplit('/')[:-1])
iteration = full_path.rsplit('/')[-1].rsplit('_')[-1].rsplit('.')[0]


def save_graph_to_txt(key:str):
    model = full[key]
    f = open("estimator.txt", 'w')

    content = ''

    for w in model.items():
        w = w[1] #weight tensor
        if w.ndim == 2:
            w = w.transpose(0,1).flatten()
        for i in w:
            content += str(i.item())+", " # tensor to float

    f.write(content[:-2])


# save_graph_to_txt('estimator_dict')
estimator = full['estimator_architecture_state_dict']
actor = full['actor_architecture_state_dict']

# TODO: TEST
loaded_graph = ppo_module.LSTM_MLP(input_size=44, hidden_size=72, output_size=12, seq_len=1, num_layers=2,
                                   output_mlp=[256, 128], activation_fn=torch.nn.LeakyReLU, device='cpu')
loaded_graph.load_state_dict(actor)
loaded_graph.init_hidden(torch.zeros(1, 1, 44))
# print(loaded_graph.architecture(torch.ones(1, 1, 44)))
# print(loaded_graph.architecture(1.2 * torch.ones(1, 1, 44)))

# loaded_estimator = ppo_module.LSTM_MLP(input_size=36, hidden_size=36, output_size=8, seq_len=1, num_layers=1,
#                                    output_mlp=[128, 128], activation_fn=torch.nn.LeakyReLU, device='cpu')
loaded_estimator = ppo_module.MLP([256, 128], torch.nn.LeakyReLU, 33, 8)
loaded_estimator.load_state_dict(estimator)
# print(loaded_estimator.architecture(torch.ones(1, 33)))
# print(loaded_estimator.architecture(1.2 * torch.ones(1, 33)))

# actor txt
print("/// actor")
actor_txt = open(dir_path + "/actor_" + iteration + ".txt", 'w')
content = ''
for w in actor.items():
    if w[0].startswith('architecture'):
        print(w[0])
        w = w[1]
        if w.ndim == 2:
            w = w.transpose(0, 1).flatten()
        for i in w:
            content += str(i.item()) + ", "

actor_txt.write(content[:-2])

#estimator txt
print("/// estimator")
estimator_txt = open(dir_path + "/estimator_" + iteration + ".txt", 'w')
content = ''
for w in estimator.items():
    if w[0].startswith('architecture'):
        print(w[0])
        w = w[1]
        if w.ndim == 2:
            w = w.transpose(0, 1).flatten()
        for i in w:
            content += str(i.item()) + ", "

estimator_txt.write(content[:-2])
