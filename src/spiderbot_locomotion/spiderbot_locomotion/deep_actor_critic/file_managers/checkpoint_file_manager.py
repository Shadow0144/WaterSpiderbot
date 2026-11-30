"""Class for managing neural network learning population checkpoint files."""

import os

from ament_index_python.packages import get_package_share_directory

from ..policy.candidate import Candidate


class CheckpointFileManager():
    """Class for managing neural network learning checkpoint files."""

    def __init__(
            self,
            filename: str = 'checkpoint.csv',
            subfolder: str = ''
            ) -> None:
        """Store the subfolder."""
        self._filename = filename
        self._subfolder = subfolder
        if not self._filename.endswith('.csv'):
            self._filename = self._filename + '.csv'

    def get_population_checkpoint_path(self) -> str:
        """Get the path to the model weights file from the share directory."""
        share_dir = get_package_share_directory('spiderbot_locomotion')
        model_path = os.path.join(share_dir, self._subfolder, 'model_weights')
        return model_path

    def get_population_checkpoint_exists(self) -> str:
        """Get if the model weight file exists."""
        filepath = self.get_population_checkpoint_path()
        full_filename = os.path.join(filepath, self._filename)
        return os.path.exists(full_filename)

    def save_population_checkpoint(
            self,
            candidates: list[Candidate],
            current_episode_number: int,
            current_candidate_number: int,
            current_generation_number: int
            ) -> None:
        """Save all the current candidate names and rewards."""
        filepath = self.get_population_checkpoint_path()
        full_filename = os.path.join(filepath, self._filename)
        with open(full_filename, 'w') as checkpoint_file:
            checkpoint_file.write(f'{current_episode_number}\n')
            checkpoint_file.write(f'{current_candidate_number}\n')
            checkpoint_file.write(f'{current_generation_number}\n')
            for candidate in candidates:
                filename = candidate.get_model_weights_filename()
                candidate_reward = candidate.get_candidate_reward()
                checkpoint_file.write(f'{filename},{candidate_reward}\n')

    def load_population_checkpoint(self) -> tuple[
            list[str],
            list[float],
            int,
            int,
            int
            ]:
        """Load the candidate names and rewards."""
        candidate_filenames = []
        candidate_rewards = []
        current_episode_number = 0
        current_candidate_number = 0
        current_generation_number = 0
        filepath = self.get_population_checkpoint_path()
        full_filename = os.path.join(filepath, self._filename)
        if (not os.path.exists(full_filename) or
           os.path.getsize(full_filename) == 0):
            raise FileNotFoundError('No model weights file found at '
                                    f'{full_filename}')
        with open(full_filename, 'r') as checkpoint_file:
            current_episode_number = int(checkpoint_file.readline())
            current_candidate_number = int(checkpoint_file.readline())
            current_generation_number = int(checkpoint_file.readline())
            for row in checkpoint_file:
                items = row.split(',')
                candidate_filenames.append([items[0]])
                candidate_rewards.append(float(items[1]))
        return (
            candidate_filenames,
            candidate_rewards,
            current_episode_number,
            current_candidate_number,
            current_generation_number
        )

    def delete_population_checkpoint(self) -> None:
        """Delete the saved population file."""
        filepath = self.get_population_checkpoint_path()
        full_filename = os.path.join(filepath, self._filename)
        if os.path.exists(full_filename):
            os.remove(full_filename)
