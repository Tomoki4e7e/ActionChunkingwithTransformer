"""Train ACT on masked sock depth, masked foot depth, and right-camera luminance."""
from imitate_episodes import main, training_parser


if __name__ == '__main__':
    parser = training_parser()
    parser.description = __doc__
    parser.set_defaults(
        dataset_dir='./dataset/prepro_data/sock_regrasping_dataset_v1_depth_mask_luma',
        ckpt_dir='./log/sock_foot_depth_luma',
        image_mode='sock_foot_depth_luma',
        state_dim=216,
        chunk_size=50,
        batch_size=8,
        lr=3e-5,
        num_epochs=1000,
    )
    main(vars(parser.parse_args()))
