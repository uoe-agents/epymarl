import torch as th


def build_td_lambda_targets(rewards, terminated, mask, target_qs, n_agents, gamma, td_lambda):
    # Assumes  <target_qs > in B*T*A and <reward >, <terminated >, <mask > in (at least) B*T-1*1
    # Initialise  last  lambda -return  for  not  terminated  episodes
    ret = target_qs.new_zeros(*target_qs.shape)
    ret[:, -1] = target_qs[:, -1] * (1 - th.sum(terminated, dim=1))
    # Backwards  recursive  update  of the "forward  view"
    for t in range(ret.shape[1] - 2, -1,  -1):
        ret[:, t] = td_lambda * gamma * ret[:, t + 1] + mask[:, t] \
                    * (rewards[:, t] + (1 - td_lambda) * gamma * target_qs[:, t + 1] * (1 - terminated[:, t]))
    # Returns lambda-return from t=0 to t=T-1, i.e. in B*T-1*A
    return ret[:, 0:-1]



def build_masks(batch):
    """Build the masks over the transitions of an episode batch.

    Returns two float tensors of shape (batch_size, T, 1), with T the number of
    transitions (`batch.max_seq_length - 1`):

    - `valid_mask[:, t]` is 1 if step t is a transition of its episode. The
      runners write the final observation of an episode into the slot after its
      last transition and mark that slot as filled, so a transition at t is a
      filled slot that is followed by another filled slot.
    - `bootstrap_mask[:, t]` is 1 if step t is valid and the episode did not
      terminate at t, so the value of the state at t + 1 should be bootstrapped
      from. Time-limit truncations are not terminations, so the last transition
      of a truncated episode keeps its bootstrap.

    Example: an episode with 3 transitions in a batch with 5 transition slots
    (slot 5, the last state of the longest episode, is not a transition).

        slot t                    0     1     2     3      4
        content                 step  step  step  final  padding
                                                  obs
        filled[t]                 1     1     1     1      0
        filled[t + 1]             1     1     1     0      0
        valid_mask[t]             1     1     1     0      0
        if the episode terminated at t=2:
        terminated[t]             0     0     1     0      0
        bootstrap_mask[t]         1     1     0     0      0
        if it was truncated at t=2 instead:
        terminated[t]             0     0     0     0      0
        bootstrap_mask[t]         1     1     1     0      0
    """
    filled = batch["filled"].float()
    valid_mask = filled[:, :-1] * filled[:, 1:]
    terminated = batch["terminated"][:, :-1].float()
    bootstrap_mask = valid_mask * (1 - terminated)
    return valid_mask, bootstrap_mask
